package tech.kyanitelabs.sandrune.app

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import tech.kyanitelabs.sandrune.SandruneEngine
import tech.kyanitelabs.sandrune.ui.SandruneMobileApp

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (SandruneEngine.nativeLoadError == null) {
            runCatching {
                SandruneEngine.setCacheDir(applicationContext.cacheDir.absolutePath)
            }
        }
        enableEdgeToEdge()
        setContent {
            SandruneMobileApp()
        }
    }
}
