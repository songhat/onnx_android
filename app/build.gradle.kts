import com.android.build.api.dsl.Packaging

plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "com.example.onnx_android"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.example.onnx_android"
        minSdk = 24
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        // Configure CMake compile flags and arguments here (they are not valid at the top-level externalNativeBuild block)
        externalNativeBuild {
            cmake {
                // Use modern C++ standard
                cppFlags += listOf("-std=c++17", "-frtti", "-fexceptions")
                // Pass OpenCV config directory (contains OpenCVConfig.cmake)
                arguments += listOf("-DOpenCV_DIR=${project.rootDir}/opencv/sdk/native/jni", "-DANDROID_STL=c++_shared")
            }
        }

        // Limit ABIs (optional, speeds up build); add others if needed
        ndk {
            abiFilters += listOf("arm64-v8a", "armeabi-v7a")
        }
    }

    buildTypes {
        debug {
            isMinifyEnabled = false
            isDebuggable = true
            isJniDebuggable = true
            // 为debug构建添加CMAKE_BUILD_TYPE=Debug参数
            externalNativeBuild {
                cmake {
                    arguments += listOf("-DCMAKE_BUILD_TYPE=Debug")
                }
            }
        }
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            // 为release构建添加CMAKE_BUILD_TYPE=Release参数
            externalNativeBuild {
                cmake {
                    arguments += listOf("-DCMAKE_BUILD_TYPE=Release")
                }
            }
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_1_8
        targetCompatibility = JavaVersion.VERSION_1_8
    }
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
            // Flags & arguments must be set inside defaultConfig.externalNativeBuild.cmake, not here.
        }
    }
    buildFeatures {
        viewBinding = true
    }

    // Ensure Gradle packages native .so libraries located in src/main/jniLibs/ABI/
    sourceSets {
        getByName("main") {
            // Default path already includes jniLibs, explicit for clarity
            jniLibs.srcDir("src/main/jniLibs")
        }
    }

    // Packaging options: keep all needed shared STL (libc++_shared.so) and OpenCV libs
    packaging {
        jniLibs {
            // If you accidentally excluded libc++_shared.so somewhere, remove that exclusion.
            // Example to exclude nothing critical: (leave empty)
            // excludes += listOf("META-INF/**")
        }
        resources {
            // Avoid warnings for license duplicates that sometimes appear in OpenCV
            excludes += "/META-INF/licenses/**"
        }
    }

}

dependencies {

    implementation(libs.appcompat)
    implementation(libs.material)
    implementation(libs.constraintlayout)
    implementation(project(":opencv"))
    testImplementation(libs.junit)
    androidTestImplementation(libs.ext.junit)
    androidTestImplementation(libs.espresso.core)
}