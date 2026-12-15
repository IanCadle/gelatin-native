plugins {
    id("com.android.application") version "8.7.2"
}

android {
    namespace = "dev.gelatin.nativebench"
    compileSdk = 35

    defaultConfig {
        applicationId = "dev.gelatin.nativebench"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildTypes {
        create("validation") {
            initWith(getByName("release"))
            isDebuggable = true
            isMinifyEnabled = false
            resValue("string", "gelatin_validation", "1")
        }
        getByName("release") {
            isDebuggable = false
            isMinifyEnabled = false
            resValue("string", "gelatin_validation", "0")
        }
    }

    sourceSets["main"].jniLibs.srcDirs("src/main/jniLibs")
}
