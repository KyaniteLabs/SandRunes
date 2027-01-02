plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "tech.kyanitelabs.sandrune.app"
    compileSdk {
        version = release(37) {
            minorApiLevel = 1
        }
    }

    defaultConfig {
        applicationId = "tech.kyanitelabs.sandrune"
        minSdk = 28
        targetSdk = 35
        versionCode = 103
        versionName = "1.0.0"

        ndk {
            abiFilters += listOf("arm64-v8a")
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

    // Defense in depth alongside the library module: the vendor/Khronos libOpenCL.so is never
    // bundled; the Adreno OpenCL backend resolves the vendor runtime through
    // <uses-native-library android:name="libOpenCL.so" android:required="false" />.
    packaging {
        jniLibs {
            excludes += "**/libOpenCL.so"
        }
    }
}

dependencies {
    implementation(project(":"))
    val composeBom = platform("androidx.compose:compose-bom:2026.12.00")
    implementation(composeBom)
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.activity:activity-compose:1.9.0")
}
