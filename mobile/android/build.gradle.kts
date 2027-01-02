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

// Opt-in Adreno OpenCL backend (libggml-opencl.so). Requires Khronos OpenCL headers + a
// link-time libOpenCL.so staged into the NDK sysroot (docs/backend/OPENCL.md, Android).
val androidOpencl = providers.gradleProperty("sandrune.androidOpencl")
    .map { it.equals("true", ignoreCase = true) }
    .orElse(false)
    .get()
val androidRequireOpencl = providers.gradleProperty("sandrune.androidRequireOpencl")
    .map { it.equals("true", ignoreCase = true) }
    .orElse(false)
    .get()
val androidNdkPath = providers.gradleProperty("sandrune.ndkPath").orNull
val androidOpenclIncludeDir = providers.gradleProperty("sandrune.androidOpenclIncludeDir").orNull
val androidOpenclLibraryDir = providers.gradleProperty("sandrune.androidOpenclLibraryDir").orNull

val cmakeArguments = mutableListOf(
    "-DANDROID_STL=c++_shared",
    "-DGGML_VULKAN=ON",
    "-DBUILD_SHARED_LIBS=ON",
    "-DSANDRUNE_ANDROID_ALL_CPU_VARIANTS=ON",
    "-DSANDRUNE_ANDROID_BUILD_JNI=ON",
    "-DSANDRUNE_ANDROID_BUILD_PROBES=OFF"
)
if (androidOpencl) {
    cmakeArguments += "-DSANDRUNE_ANDROID_OPENCL=ON"
    if (androidRequireOpencl) {
        cmakeArguments += "-DSANDRUNE_ANDROID_REQUIRE_OPENCL=ON"
    }
    if (!androidOpenclIncludeDir.isNullOrBlank()) {
        cmakeArguments += "-DSANDRUNE_ANDROID_OPENCL_INCLUDE_DIR=$androidOpenclIncludeDir"
    }
    if (!androidOpenclLibraryDir.isNullOrBlank()) {
        cmakeArguments += "-DSANDRUNE_ANDROID_OPENCL_LIBRARY_DIR=$androidOpenclLibraryDir"
    }
}

android {
    namespace = "tech.kyanitelabs.sandrune"
    if (!androidNdkPath.isNullOrBlank()) {
        ndkPath = androidNdkPath
        val srcProps = file("$androidNdkPath/source.properties")
        val rev = if (srcProps.isFile) {
            srcProps.readLines()
                .firstOrNull { it.trim().startsWith("Pkg.Revision") }
                ?.substringAfter("=")
                ?.trim()
        } else {
            null
        }
        ndkVersion = if (!rev.isNullOrEmpty()) rev else file(androidNdkPath).name
    }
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
                    arguments(*cmakeArguments.toTypedArray())
                }
            }
        }
    }

    // The link-time Khronos OpenCL ICD loader must never ship: on device the Adreno backend
    // dlopens the vendor libOpenCL.so granted by <uses-native-library> in the app manifest.
    packaging {
        jniLibs {
            excludes += "**/libOpenCL.so"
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
