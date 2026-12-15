//! Real native `rapier3d 0.36.1` rigid-body dynamics & collision detection bridge.
//! Steps deterministically at locked 60 Hz substeps and outputs exact `[x, y, z]` positions
//! and `[qx, qy, qz, qw]` quaternions ready for `RenderInstanceGpu` / `gelatin-xform` sync.

use rapier3d::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyKind {
    Fixed,
    Dynamic,
    KinematicPositionBased,
}

#[derive(Clone, Copy, Debug)]
pub enum ColliderShape {
    Cuboid { hx: f32, hy: f32, hz: f32 },
    Ball { radius: f32 },
    CapsuleY { half_height: f32, radius: f32 },
}

#[derive(Clone, Copy, Debug)]
pub struct RigidBodyDesc {
    pub kind: BodyKind,
    pub position: [f32; 3],
    pub rotation: [f32; 4], // [x, y, z, w]
    pub linear_velocity: [f32; 3],
    pub mass: f32,
}

impl Default for RigidBodyDesc {
    fn default() -> Self {
        Self {
            kind: BodyKind::Dynamic,
            position: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            linear_velocity: [0.0, 0.0, 0.0],
            mass: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ColliderDesc {
    pub shape: ColliderShape,
    pub restitution: f32,
    pub friction: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PhysicsStepStats {
    pub step_index: u64,
    pub active_bodies: usize,
    pub contact_pairs: usize,
    pub substeps: u32,
}

/// Real `rapier3d 0.36.1` deterministic 60 Hz rigid-body simulation world.
pub struct PhysicsWorldBridge {
    pub gravity: [f32; 3],
    pub fixed_dt: f32,
    accumulator: f32,
    pipeline: PhysicsPipeline,
    integration_parameters: IntegrationParameters,
    islands: IslandManager,
    broad_phase: BroadPhaseBvh,
    narrow_phase: NarrowPhase,
    bodies: RigidBodySet,
    colliders: ColliderSet,
    impulse_joints: ImpulseJointSet,
    multibody_joints: MultibodyJointSet,
    soft_bodies: SoftBodySet,
    ccd_solver: CCDSolver,
    handles: Vec<RigidBodyHandle>,
    step_index: u64,
}

impl PhysicsWorldBridge {
    pub fn new(gravity: [f32; 3]) -> Self {
        let mut integration_parameters = IntegrationParameters::default();
        integration_parameters.dt = 1.0 / 60.0;
        Self {
            gravity,
            fixed_dt: 1.0 / 60.0,
            accumulator: 0.0,
            pipeline: PhysicsPipeline::new(),
            integration_parameters,
            islands: IslandManager::new(),
            broad_phase: BroadPhaseBvh::new(),
            narrow_phase: NarrowPhase::new(),
            bodies: RigidBodySet::new(),
            colliders: ColliderSet::new(),
            impulse_joints: ImpulseJointSet::new(),
            multibody_joints: MultibodyJointSet::new(),
            soft_bodies: SoftBodySet::new(),
            ccd_solver: CCDSolver::new(),
            handles: Vec::new(),
            step_index: 0,
        }
    }

    /// Add a static ground slab whose top surface lies at `y = top_y`.
    pub fn add_ground_slab(&mut self, half_extent: f32, top_y: f32) -> usize {
        let half_thick = 0.5;
        self.add_body(
            RigidBodyDesc {
                kind: BodyKind::Fixed,
                position: [0.0, top_y - half_thick, 0.0],
                ..Default::default()
            },
            Some(ColliderDesc {
                shape: ColliderShape::Cuboid {
                    hx: half_extent,
                    hy: half_thick,
                    hz: half_extent,
                },
                restitution: 0.25,
                friction: 0.8,
            }),
        )
    }

    pub fn add_body(&mut self, desc: RigidBodyDesc, collider: Option<ColliderDesc>) -> usize {
        let builder = match desc.kind {
            BodyKind::Fixed => RigidBodyBuilder::fixed(),
            BodyKind::Dynamic => RigidBodyBuilder::dynamic(),
            BodyKind::KinematicPositionBased => RigidBodyBuilder::kinematic_position_based(),
        };
        let rot = Rotation::from_xyzw(desc.rotation[0], desc.rotation[1], desc.rotation[2], desc.rotation[3]);
        let rb = builder
            .translation(Vector::new(desc.position[0], desc.position[1], desc.position[2]))
            .rotation(rot.to_scaled_axis())
            .linvel(Vector::new(
                desc.linear_velocity[0],
                desc.linear_velocity[1],
                desc.linear_velocity[2],
            ))
            .additional_mass(if desc.kind == BodyKind::Dynamic { desc.mass.max(0.01) } else { 0.0 })
            .build();
        let rb_handle = self.bodies.insert(rb);

        if let Some(cd) = collider {
            let cb = match cd.shape {
                ColliderShape::Cuboid { hx, hy, hz } => ColliderBuilder::cuboid(hx, hy, hz),
                ColliderShape::Ball { radius } => ColliderBuilder::ball(radius),
                ColliderShape::CapsuleY { half_height, radius } => {
                    ColliderBuilder::capsule_y(half_height, radius)
                }
            };
            let col = cb
                .restitution(cd.restitution)
                .friction(cd.friction)
                .build();
            self.colliders.insert_with_parent(col, rb_handle, &mut self.bodies);
        }

        let id = self.handles.len();
        self.handles.push(rb_handle);
        id
    }

    pub fn body_position(&self, id: usize) -> Option<[f32; 3]> {
        let h = *self.handles.get(id)?;
        let rb = self.bodies.get(h)?;
        let t = rb.translation();
        Some([t.x, t.y, t.z])
    }

    pub fn body_rotation(&self, id: usize) -> Option<[f32; 4]> {
        let h = *self.handles.get(id)?;
        let rb = self.bodies.get(h)?;
        let q = rb.rotation();
        Some([q.x, q.y, q.z, q.w])
    }

    /// Return the 3x4 row-major affine rows `(m0, m1, m2)` matching Gelatin 4's `RenderInstanceGpu`.
    pub fn body_affine_rows(&self, id: usize, scale: [f32; 3]) -> Option<([f32; 4], [f32; 4], [f32; 4])> {
        let p = self.body_position(id)?;
        let q = self.body_rotation(id)?;
        let col_m = gelatin_anim::compose_trs_mat4(p, q, scale);
        // Transpose column-major `col_m` into 3 row-major `vec4f` rows
        Some((
            [col_m[0], col_m[4], col_m[8], col_m[12]],
            [col_m[1], col_m[5], col_m[9], col_m[13]],
            [col_m[2], col_m[6], col_m[10], col_m[14]],
        ))
    }

    pub fn body_count(&self) -> usize {
        self.handles.len()
    }

    pub fn contact_pair_count(&self) -> usize {
        self.narrow_phase
            .contact_pairs()
            .filter(|cp| cp.has_any_active_contact())
            .count()
    }

    /// Execute one exact `rapier3d` simulation step with timestep `dt`.
    pub fn step(&mut self, dt: f32) -> PhysicsStepStats {
        self.integration_parameters.dt = dt.max(0.0);
        self.pipeline.step(
            Vector::new(self.gravity[0], self.gravity[1], self.gravity[2]),
            &self.integration_parameters,
            &mut self.islands,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.soft_bodies,
            &mut self.ccd_solver,
            &(),
            &(),
        );
        self.step_index += 1;
        PhysicsStepStats {
            step_index: self.step_index,
            active_bodies: self.islands.active_bodies().count(),
            contact_pairs: self.contact_pair_count(),
            substeps: 1,
        }
    }

    /// Locked 60 Hz deterministic fixed-timestep accumulator (max 4 substeps/frame to prevent spiral-of-death).
    pub fn step_fixed(&mut self, frame_dt: f32) -> PhysicsStepStats {
        self.accumulator += frame_dt.clamp(0.0, self.fixed_dt * 4.0);
        let mut substeps = 0u32;
        while self.accumulator + 1e-6 >= self.fixed_dt && substeps < 4 {
            self.step(self.fixed_dt);
            self.accumulator = (self.accumulator - self.fixed_dt).max(0.0);
            substeps += 1;
        }
        PhysicsStepStats {
            step_index: self.step_index,
            active_bodies: self.islands.active_bodies().count(),
            contact_pairs: self.contact_pair_count(),
            substeps,
        }
    }
}
