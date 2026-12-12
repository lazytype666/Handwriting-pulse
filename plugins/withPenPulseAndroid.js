const {
  withAndroidColors,
  withAndroidManifest,
  withAppBuildGradle,
  withDangerousMod,
  withGradleProperties,
  withProjectBuildGradle,
} = require('@expo/config-plugins');
const fs = require('fs');
const path = require('path');

const PROGUARD_MARKER = '# --- PENPULSE RELEASE KEEP RULES ---';
const PROGUARD_RULES = `
${PROGUARD_MARKER}
# rn-mlkit-ocr uses Java reflection (Class.forName / getMethod) to load Chinese & Latin ML Kit recognizers.
# Without these rules, R8 minification strips the reflected classes and crashes offline OCR in Release APKs.
-keep class com.rnmlkitocr.** { *; }
-keep class com.google.mlkit.vision.text.** { *; }
-keep class com.google.mlkit.vision.common.** { *; }
-keepclassmembers class com.google.mlkit.vision.text.** { *; }

# Keep Skia, Gesture Handler, and Reanimated Worklets JNI entrypoints intact under R8
-keep class com.shopify.reactnative.skia.** { *; }
-keep class com.swmansion.worklets.** { *; }
-keep class com.swmansion.gesturehandler.** { *; }
-dontwarn com.google.mlkit.**
`;

const RELEASE_SIGNING_MARKER = '// --- PENPULSE RELEASE SIGNING ---';
const SHORT_CXX_MARKER = '// --- PENPULSE WINDOWS SHORT CXX STAGING ---';
const SHORT_CXX_SNIPPET = `
${SHORT_CXX_MARKER}
if (System.getProperty("os.name").toLowerCase().contains("windows")) {
    subprojects { subproject ->
        subproject.plugins.withId("com.android.library") {
            if (new File(subproject.projectDir, "CMakeLists.txt").exists()) {
                def androidExt = subproject.extensions.findByName("android")
                if (androidExt != null) {
                    def driveRoot = rootProject.projectDir.toPath().getRoot().toFile()
                    def shortHash = Integer.toHexString(subproject.name.hashCode())
                    androidExt.externalNativeBuild.cmake.buildStagingDirectory = new File(driveRoot, ".p/" + shortHash)
                    androidExt.defaultConfig.externalNativeBuild.cmake.arguments("-DCMAKE_OBJECT_PATH_MAX=240")
                }
            }
        }
    }
}
`;

function withPenPulseAndroid(config) {
  // 1. AndroidManifest: allow LAN/self-hosted HTTP backend (BYOK/Ollama), disable auto-backup of local API key
  config = withAndroidManifest(config, (cfg) => {
    const manifest = cfg.modResults.manifest;
    const app = manifest.application?.[0];
    if (app && app.$) {
      app.$['android:usesCleartextTraffic'] = 'true';
      app.$['android:allowBackup'] = 'false';
    }
    // Keep permissions clean for production installs
    if (Array.isArray(manifest['uses-permission'])) {
      const hasNetworkState = manifest['uses-permission'].some(
        (item) => item?.$?.['android:name'] === 'android.permission.ACCESS_NETWORK_STATE',
      );
      if (!hasNetworkState) {
        manifest['uses-permission'].push({
          $: { 'android:name': 'android.permission.ACCESS_NETWORK_STATE' },
        });
      }
    }
    return cfg;
  });

  // 2. Brand colors matching PenPulse ink-green & warm math paper
  config = withAndroidColors(config, (cfg) => {
    const resources = cfg.modResults.resources;
    if (resources && Array.isArray(resources.color)) {
      const setColor = (name, val) => {
        const hit = resources.color.find((c) => c?.$?.name === name);
        if (hit) hit._ = val;
        else resources.color.push({ $: { name }, _: val });
      };
      setColor('colorPrimary', '#253F35');
      setColor('splashscreen_background', '#F7FAF8');
    }
    return cfg;
  });

  // 3. Gradle properties: optimize release APK for real Android phones/tablets (ARM64 + ARMv7), enable resource shrinking
  config = withGradleProperties(config, (cfg) => {
    const updates = {
      reactNativeArchitectures: 'armeabi-v7a,arm64-v8a',
      'android.enableMinifyInReleaseBuilds': 'true',
      'android.enableShrinkResourcesInReleaseBuilds': 'true',
      'org.gradle.jvmargs': '-Xmx3072m -XX:MaxMetaspaceSize=768m',
    };
    for (const [key, value] of Object.entries(updates)) {
      const idx = cfg.modResults.findIndex((item) => item.type === 'property' && item.key === key);
      if (idx >= 0) {
        cfg.modResults[idx].value = value;
      } else {
        cfg.modResults.push({ type: 'property', key, value });
      }
    }
    return cfg;
  });

  // 4. App build.gradle: support dedicated Release Keystore via env vars (falls back cleanly to debug keystore when unset)
  config = withAppBuildGradle(config, (cfg) => {
    let src = cfg.modResults.contents;
    if (!src.includes(RELEASE_SIGNING_MARKER)) {
      src = src.replace(
        /signingConfigs\s*\{\s*debug\s*\{[\s\S]*?\}\s*\}/,
        (match) => `${match.slice(0, -1)}
        ${RELEASE_SIGNING_MARKER}
        release {
            def ksPath = System.getenv("PENPULSE_KEYSTORE_PATH") ?: findProperty("PENPULSE_KEYSTORE_PATH")
            if (ksPath) {
                storeFile file(ksPath)
                storePassword(System.getenv("PENPULSE_STORE_PASSWORD") ?: findProperty("PENPULSE_STORE_PASSWORD") ?: "")
                keyAlias(System.getenv("PENPULSE_KEY_ALIAS") ?: findProperty("PENPULSE_KEY_ALIAS") ?: "penpulse")
                keyPassword(System.getenv("PENPULSE_KEY_PASSWORD") ?: findProperty("PENPULSE_KEY_PASSWORD") ?: "")
            } else {
                storeFile file('debug.keystore')
                storePassword 'android'
                keyAlias 'androiddebugkey'
                keyPassword 'android'
            }
        }
    }`,
      );
      src = src.replace(
        /(buildTypes\s*\{[\s\S]*?release\s*\{[\s\S]*?)signingConfig\s+signingConfigs\.debug/,
        '$1signingConfig signingConfigs.release',
      );
      // Configure short CMake staging dir + object path hashing directly during :app evaluation on Windows
      src = src.replace(
        /(buildConfigField\s+"String",\s+"REACT_NATIVE_RELEASE_LEVEL"[^\n]*\n)/,
        `$1
        if (System.getProperty("os.name").toLowerCase().contains("windows")) {
            externalNativeBuild {
                cmake {
                    arguments "-DCMAKE_OBJECT_PATH_MAX=240"
                }
            }
        }
`,
      );
      src = src.replace(
        /(\n\s*signingConfigs\s*\{)/,
        `
    if (System.getProperty("os.name").toLowerCase().contains("windows")) {
        externalNativeBuild {
            cmake {
                buildStagingDirectory = new File(rootProject.projectDir.toPath().getRoot().toFile(), ".p/a")
            }
        }
    }
$1`,
      );
      cfg.modResults.contents = src;
    }
    return cfg;
  });

  // 5. Redirect CMake .cxx staging dir on Windows to prevent Ninja 260-char MAX_PATH failures
  config = withProjectBuildGradle(config, (cfg) => {
    if (!cfg.modResults.contents.includes(SHORT_CXX_MARKER)) {
      cfg.modResults.contents = cfg.modResults.contents.trimEnd() + '\n' + SHORT_CXX_SNIPPET;
    }
    return cfg;
  });

  // 6. ProGuard keep rules for ML Kit reflection + Skia + Worklets
  config = withDangerousMod(config, [
    'android',
    async (cfg) => {
      const proguardPath = path.join(
        cfg.modRequest.platformProjectRoot,
        'app',
        'proguard-rules.pro',
      );
      if (fs.existsSync(proguardPath)) {
        const current = fs.readFileSync(proguardPath, 'utf8');
        if (!current.includes(PROGUARD_MARKER)) {
          fs.writeFileSync(proguardPath, current.trimEnd() + '\n' + PROGUARD_RULES, 'utf8');
        }
      }
      return cfg;
    },
  ]);

  return config;
}

module.exports = withPenPulseAndroid;
