plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("kotlin-parcelize")
}

android {
    namespace   = "com.mobilellm"
    compileSdk  = 35

    defaultConfig {
        applicationId = "com.mobilellm"
        minSdk        = 31   // Android 12 – baseline for Galaxy S25 support
        targetSdk     = 35
        versionCode   = 1
        versionName   = "1.0.0"

        // Only build for arm64-v8a (Galaxy S25 / Snapdragon 8 Elite)
        ndk { abiFilters += "arm64-v8a" }

        externalNativeBuild {
            cmake {
                cppFlags("-std=c++17")
                arguments(
                    // Release build: full optimisations
                    "-DCMAKE_BUILD_TYPE=Release",
                    // Enable NEON (mandatory on arm64, but explicit is clearer)
                    "-DANDROID_ARM_NEON=TRUE",
                    // Use clang from NDK
                    "-DANDROID_TOOLCHAIN=clang",
                )
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled   = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            // No debug symbols in release APK
            ndk { debugSymbolLevel = "NONE" }
        }
        debug {
            isDebuggable = true
            isJniDebuggable = true
        }
    }

    externalNativeBuild {
        cmake {
            path    = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    buildFeatures {
        viewBinding = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    // Optimise APK size
    packaging {
        resources { excludes += "/META-INF/**" }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.lifecycle:lifecycle-viewmodel-ktx:2.8.4")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.4")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
}
