plugins {
    id("com.android.library") version "9.5.3"
    // Kotlin compiles through AGP 9 built-in Kotlin (KGP 2.2.10, the same 2.2
    // line the Compose BOM 2026.12.00 artifacts carry); this plugin provides
    // the Compose compiler and keeps KGP aligned to 2.2.10.
    id("org.jetbrains.kotlin.plugin.compose") version "2.2.10"
}

val skipNativeBuild = providers.gradleProperty("sandrune.skipNativeBuild")
    .map { it.equals("true", ignoreCase = true) }
    .orElse(false)
    .get()

android {
    namespace = "tech.kyanitelabs.sandrune"
    compileSdk {
        version = release(37) {
            minorApiLevel = 1
        }
    }

    defaultConfig {
        minSdk = 28
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }

        if (!skipNativeBuild) {
            externalNativeBuild {
                cmake {
                    arguments(
                        "-DANDROID_STL=c++_shared",
                        "-DGGML_VULKAN=ON",
                        "-DBUILD_SHARED_LIBS=ON",
                        "-DSANDRUNE_ANDROID_ALL_CPU_VARIANTS=ON",
                        "-DSANDRUNE_ANDROID_BUILD_JNI=ON",
                        "-DSANDRUNE_ANDROID_BUILD_PROBES=OFF"
                    )
                }
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
    }

    sourceSets {
        getByName("main") {
            manifest.srcFile("src/main/AndroidManifest.xml")
            kotlin.srcDirs("kotlin")
        }
        getByName("test") {
            kotlin.srcDirs("src/test/kotlin")
        }
    }

    if (!skipNativeBuild) {
        externalNativeBuild {
            cmake {
                path = file("CMakeLists.txt")
                version = "3.22.1"
            }
        }
    }
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2026.12.00")
    implementation(composeBom)
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.runtime:runtime")
    implementation("androidx.activity:activity-compose:1.9.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.11.0")
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
    androidTestImplementation("androidx.test:runner:1.7.0")
}
