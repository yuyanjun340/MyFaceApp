package com.example.facedectappex;

import android.content.Context;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;

/**
 * Copies OpenCV model files from assets into the app's internal storage.
 * OpenCV's face APIs take a filesystem path, not an AssetManager handle, so we
 * materialize each model once and reuse it on subsequent launches.
 */
public final class AssetLoader {

    private AssetLoader() {
    }

    public static File copyAsset(Context context, String assetName) throws IOException {
        File outDir = new File(context.getFilesDir(), "models");
        if (!outDir.exists() && !outDir.mkdirs()) {
            throw new IOException("无法创建模型目录: " + outDir);
        }
        File out = new File(outDir, assetName);
        // Reuse a previously copied file. A non-zero size means the copy finished.
        if (out.exists() && out.length() > 0) {
            return out;
        }
        File tmp = new File(outDir, assetName + ".tmp");
        try (InputStream in = context.getAssets().open(assetName);
             OutputStream os = new FileOutputStream(tmp)) {
            byte[] buffer = new byte[1 << 16];
            int read;
            while ((read = in.read(buffer)) != -1) {
                os.write(buffer, 0, read);
            }
        }
        if (!tmp.renameTo(out)) {
            // Fall back to a direct copy if the atomic rename is not supported.
            try (InputStream in = context.getAssets().open(assetName);
                 OutputStream os = new FileOutputStream(out)) {
                byte[] buffer = new byte[1 << 16];
                int read;
                while ((read = in.read(buffer)) != -1) {
                    os.write(buffer, 0, read);
                }
            }
            //noinspection ResultOfMethodCallIgnored
            tmp.delete();
        }
        return out;
    }
}
