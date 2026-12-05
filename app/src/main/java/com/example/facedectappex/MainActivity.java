package com.example.facedectappex;

import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.media.ExifInterface;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.ImageView;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.EdgeToEdge;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.PickVisualMediaRequest;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;

import org.opencv.android.Utils;
import org.opencv.core.Mat;
import org.opencv.imgproc.Imgproc;

import java.io.InputStream;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends AppCompatActivity {

    static {
        // Native library shipped by the org.opencv:opencv AAR.
        System.loadLibrary("opencv_java5");
    }

    /** Cosine-similarity threshold from the SFace reference implementation. */
    private static final double MATCH_THRESHOLD = 0.363;
    /** Similarity at or above which the "recognition succeeded" prompt plays. */
    private static final double SUCCESS_THRESHOLD = 0.6;
    private static final int MAX_DECODE_DIMENSION = 1600;

    /** Credentials required to register a face. */
    private static final String DEFAULT_USERNAME = "admin";
    private static final String DEFAULT_PASSWORD = "123456";

    private ImageView imageView;
    private EditText nameInput;
    private EditText usernameInput;
    private EditText passwordInput;
    private TextView resultText;
    private Button pickBtn, registerBtn, recognizeBtn, cameraBtn;

    private FaceDetector faceDetector;
    private FaceRecognizer faceRecognizer;
    private FaceStore faceStore;
    private VoiceAnnouncer voice;

    private final ExecutorService io = Executors.newSingleThreadExecutor();
    private final Handler main = new Handler(Looper.getMainLooper());

    private volatile boolean modelsReady;
    private boolean processing;

    // State for the currently loaded image; only mutated on the main thread.
    private Bitmap baseBitmap;
    private Mat currentBgr;
    private Mat currentFaces;

    private final ActivityResultLauncher<PickVisualMediaRequest> picker =
            registerForActivityResult(new ActivityResultContracts.PickVisualMedia(), uri -> {
                if (uri != null) {
                    loadAndDetect(uri);
                }
            });

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        EdgeToEdge.enable(this);
        setContentView(R.layout.activity_main);

        final int basePad = Math.round(16 * getResources().getDisplayMetrics().density);
        View root = findViewById(R.id.main);
        ViewCompat.setOnApplyWindowInsetsListener(root, (v, insets) -> {
            Insets bars = insets.getInsets(WindowInsetsCompat.Type.systemBars());
            v.setPadding(basePad + bars.left, basePad + bars.top, basePad + bars.right, basePad + bars.bottom);
            return insets;
        });

        imageView = findViewById(R.id.imageView);
        nameInput = findViewById(R.id.nameInput);
        usernameInput = findViewById(R.id.usernameInput);
        passwordInput = findViewById(R.id.passwordInput);
        resultText = findViewById(R.id.resultText);
        pickBtn = findViewById(R.id.pickBtn);
        registerBtn = findViewById(R.id.registerBtn);
        recognizeBtn = findViewById(R.id.recognizeBtn);
        cameraBtn = findViewById(R.id.cameraBtn);

        faceStore = new FaceStore(this);
        voice = new VoiceAnnouncer(this);

        pickBtn.setOnClickListener(v -> picker.launch(new PickVisualMediaRequest.Builder()
                .setMediaType(ActivityResultContracts.PickVisualMedia.ImageOnly.INSTANCE)
                .build()));
        registerBtn.setOnClickListener(v -> registerFace());
        recognizeBtn.setOnClickListener(v -> recognizeFaces());
        cameraBtn.setOnClickListener(v -> startActivity(new Intent(this, CameraActivity.class)));

        refreshButtonState();
        resultText.setText(R.string.loading_models);
        loadModels();
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        io.shutdownNow();
        if (voice != null) {
            voice.shutdown();
        }
        if (currentBgr != null) {
            currentBgr.release();
        }
        if (currentFaces != null) {
            currentFaces.release();
        }
    }

    // ---------------------------------------------------------------- models

    private void loadModels() {
        io.execute(() -> {
            try {
                String detectorPath = AssetLoader
                        .copyAsset(this, "face_detection_yunet_2023mar.onnx").getAbsolutePath();
                String recognizerPath = AssetLoader
                        .copyAsset(this, "face_recognition_sface_2021dec.onnx").getAbsolutePath();
                FaceDetector detector = new FaceDetector(detectorPath);
                FaceRecognizer recognizer = new FaceRecognizer(recognizerPath);
                main.post(() -> {
                    faceDetector = detector;
                    faceRecognizer = recognizer;
                    modelsReady = true;
                    refreshButtonState();
                    resultText.setText(R.string.models_ready);
                });
            } catch (Throwable t) {
                main.post(() -> {
                    modelsReady = false;
                    refreshButtonState();
                    resultText.setText(getString(R.string.models_failed, String.valueOf(t.getMessage())));
                });
            }
        });
    }

    // ----------------------------------------------------------- image input

    private void loadAndDetect(Uri uri) {
        if (!modelsReady) {
            return;
        }
        processing = true;
        refreshButtonState();
        resultText.setText(R.string.processing);

        io.execute(() -> {
            Mat bgr = null;
            Mat faces = null;
            try {
                Bitmap bitmap = decodeBitmap(uri);
                Mat rgba = new Mat();
                bgr = new Mat();
                Utils.bitmapToMat(bitmap, rgba);
                Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR);
                rgba.release();
                faces = faceDetector.detect(bgr);

                final Mat resultBgr = bgr;
                final Mat resultFaces = faces;
                final Bitmap resultBitmap = bitmap;
                main.post(() -> {
                    if (currentBgr != null) {
                        currentBgr.release();
                    }
                    if (currentFaces != null) {
                        currentFaces.release();
                    }
                    baseBitmap = resultBitmap;
                    currentBgr = resultBgr;
                    currentFaces = resultFaces;
                    processing = false;
                    renderFaces(null);
                    int count = resultFaces.rows();
                    resultText.setText(count == 0
                            ? getString(R.string.no_face)
                            : getString(R.string.detected_faces, count));
                    refreshButtonState();
                });
            } catch (Throwable t) {
                if (bgr != null) {
                    bgr.release();
                }
                if (faces != null) {
                    faces.release();
                }
                main.post(() -> {
                    processing = false;
                    refreshButtonState();
                    resultText.setText(R.string.result_placeholder);
                    Toast.makeText(this, "图片处理失败：" + t.getMessage(), Toast.LENGTH_LONG).show();
                });
            }
        });
    }

    // -------------------------------------------------------------- register

    private void registerFace() {
        if (!modelsReady || currentBgr == null || currentFaces == null || currentFaces.rows() == 0) {
            Toast.makeText(this, R.string.pick_first, Toast.LENGTH_SHORT).show();
            return;
        }
        final String name = nameInput.getText().toString().trim();
        if (name.isEmpty()) {
            Toast.makeText(this, R.string.enter_name, Toast.LENGTH_SHORT).show();
            return;
        }

        final String username = usernameInput.getText().toString().trim();
        final String password = passwordInput.getText().toString();
        if (!DEFAULT_USERNAME.equals(username) || !DEFAULT_PASSWORD.equals(password)) {
            Toast.makeText(this, R.string.auth_failed, Toast.LENGTH_SHORT).show();
            return;
        }

        final int index = largestFaceIndex(currentFaces);
        final Mat bgr = currentBgr;
        final Mat faces = currentFaces;
        processing = true;
        refreshButtonState();

        io.execute(() -> {
            try {
                float[] feature = extractFeature(bgr, faces, index);
                faceStore.add(name, feature);
                main.post(() -> {
                    processing = false;
                    refreshButtonState();
                    Toast.makeText(this, getString(R.string.registered, name), Toast.LENGTH_SHORT).show();
                    resultText.setText(getString(R.string.registered, name)
                            + "（人脸库共 " + faceStore.size() + " 条）");
                });
            } catch (Throwable t) {
                main.post(() -> {
                    processing = false;
                    refreshButtonState();
                    Toast.makeText(this, "注册失败：" + t.getMessage(), Toast.LENGTH_LONG).show();
                });
            }
        });
    }

    // ------------------------------------------------------------- recognize

    private void recognizeFaces() {
        if (!modelsReady || currentBgr == null || currentFaces == null || currentFaces.rows() == 0) {
            Toast.makeText(this, R.string.pick_first, Toast.LENGTH_SHORT).show();
            return;
        }
        if (faceStore.size() == 0) {
            Toast.makeText(this, R.string.register_empty_store, Toast.LENGTH_SHORT).show();
            return;
        }

        final Mat bgr = currentBgr;
        final Mat faces = currentFaces;
        final int count = faces.rows();
        processing = true;
        refreshButtonState();

        io.execute(() -> {
            try {
                String[] labels = new String[count];
                StringBuilder summary = new StringBuilder();
                boolean success = false;
                for (int i = 0; i < count; i++) {
                    float[] feature = extractFeature(bgr, faces, i);
                    FaceStore.Match match = faceStore.bestMatch(feature, MATCH_THRESHOLD);
                    if (match != null) {
                        labels[i] = String.format(Locale.US, "%s %.2f", match.name, match.score);
                        summary.append(String.format(Locale.US,
                                "人脸%d：%s（相似度 %.3f）\n", i + 1, match.name, match.score));
                        if (match.score >= SUCCESS_THRESHOLD) {
                            success = true;
                        }
                    } else {
                        labels[i] = getString(R.string.unknown);
                        summary.append(String.format(Locale.US, "人脸%d：%s\n",
                                i + 1, getString(R.string.unknown)));
                    }
                }
                final String text = summary.toString().trim();
                final boolean recognized = success;
                main.post(() -> {
                    processing = false;
                    refreshButtonState();
                    renderFaces(labels);
                    resultText.setText(getString(R.string.recognize_summary) + "\n" + text);
                    if (recognized) {
                        voice.speakSuccess();
                    }
                });
            } catch (Throwable t) {
                main.post(() -> {
                    processing = false;
                    refreshButtonState();
                    Toast.makeText(this, "识别失败：" + t.getMessage(), Toast.LENGTH_LONG).show();
                });
            }
        });
    }

    // ---------------------------------------------------------------- helpers

    private float[] extractFeature(Mat bgr, Mat faces, int index) {
        Mat faceRow = faces.row(index);
        Mat aligned = faceRecognizer.alignCrop(bgr, faceRow);
        Mat feature = faceRecognizer.feature(aligned);
        try {
            return FaceRecognizer.toFloatArray(feature);
        } finally {
            aligned.release();
            feature.release();
        }
    }

    private static int largestFaceIndex(Mat faces) {
        float[] row = new float[15];
        int best = 0;
        float bestArea = -1f;
        for (int i = 0; i < faces.rows(); i++) {
            faces.get(i, 0, row);
            float area = row[2] * row[3];
            if (area > bestArea) {
                bestArea = area;
                best = i;
            }
        }
        return best;
    }

    private void renderFaces(String[] labels) {
        if (baseBitmap == null || currentFaces == null) {
            return;
        }
        Bitmap mutable = baseBitmap.copy(Bitmap.Config.ARGB_8888, true);
        Canvas canvas = new Canvas(mutable);

        Paint boxPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        boxPaint.setStyle(Paint.Style.STROKE);
        boxPaint.setStrokeWidth(Math.max(2f, mutable.getWidth() / 320f));
        boxPaint.setColor(Color.GREEN);

        Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        textPaint.setColor(Color.WHITE);
        textPaint.setTextSize(Math.max(24f, mutable.getWidth() / 28f));

        Paint labelBg = new Paint(Paint.ANTI_ALIAS_FLAG);
        labelBg.setColor(0xAA000000);

        float[] row = new float[15];
        for (int i = 0; i < currentFaces.rows(); i++) {
            currentFaces.get(i, 0, row);
            float x = row[0], y = row[1], w = row[2], h = row[3];
            canvas.drawRect(x, y, x + w, y + h, boxPaint);

            String label = (labels != null && i < labels.length) ? labels[i] : null;
            if (label != null) {
                float textWidth = textPaint.measureText(label);
                float textSize = textPaint.getTextSize();
                float top = Math.max(0f, y - textSize - 10f);
                canvas.drawRect(x, top, x + textWidth + 16f, top + textSize + 10f, labelBg);
                canvas.drawText(label, x + 8f, top + textSize + 2f, textPaint);
            }
        }
        imageView.setImageBitmap(mutable);
    }

    private void refreshButtonState() {
        boolean idle = modelsReady && !processing;
        pickBtn.setEnabled(idle);
        boolean hasFaces = idle && currentFaces != null && currentFaces.rows() > 0;
        registerBtn.setEnabled(hasFaces);
        recognizeBtn.setEnabled(hasFaces);
    }

    private Bitmap decodeBitmap(Uri uri) throws Exception {
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        try (InputStream in = getContentResolver().openInputStream(uri)) {
            BitmapFactory.decodeStream(in, null, bounds);
        }

        int sampleSize = 1;
        int maxDimension = Math.max(bounds.outWidth, bounds.outHeight);
        while (maxDimension / sampleSize > MAX_DECODE_DIMENSION) {
            sampleSize *= 2;
        }

        BitmapFactory.Options options = new BitmapFactory.Options();
        options.inSampleSize = sampleSize;
        Bitmap bitmap;
        try (InputStream in = getContentResolver().openInputStream(uri)) {
            bitmap = BitmapFactory.decodeStream(in, null, options);
        }
        if (bitmap == null) {
            throw new IllegalStateException("无法解码所选图片");
        }

        int orientation = ExifInterface.ORIENTATION_NORMAL;
        try (InputStream in = getContentResolver().openInputStream(uri)) {
            if (in != null) {
                ExifInterface exif = new ExifInterface(in);
                orientation = exif.getAttributeInt(ExifInterface.TAG_ORIENTATION,
                        ExifInterface.ORIENTATION_NORMAL);
            }
        } catch (Exception ignored) {
            // Orientation is optional; proceed with the decoded bitmap as-is.
        }
        return applyOrientation(bitmap, orientation);
    }

    private static Bitmap applyOrientation(Bitmap bitmap, int orientation) {
        Matrix matrix = new Matrix();
        switch (orientation) {
            case ExifInterface.ORIENTATION_ROTATE_90:
                matrix.postRotate(90);
                break;
            case ExifInterface.ORIENTATION_ROTATE_180:
                matrix.postRotate(180);
                break;
            case ExifInterface.ORIENTATION_ROTATE_270:
                matrix.postRotate(270);
                break;
            case ExifInterface.ORIENTATION_FLIP_HORIZONTAL:
                matrix.postScale(-1, 1);
                break;
            case ExifInterface.ORIENTATION_FLIP_VERTICAL:
                matrix.postScale(1, -1);
                break;
            case ExifInterface.ORIENTATION_TRANSPOSE:
                matrix.postRotate(90);
                matrix.postScale(-1, 1);
                break;
            case ExifInterface.ORIENTATION_TRANSVERSE:
                matrix.postRotate(270);
                matrix.postScale(-1, 1);
                break;
            default:
                return bitmap;
        }
        try {
            Bitmap rotated = Bitmap.createBitmap(bitmap, 0, 0,
                    bitmap.getWidth(), bitmap.getHeight(), matrix, true);
            if (rotated != bitmap) {
                bitmap.recycle();
            }
            return rotated;
        } catch (OutOfMemoryError e) {
            return bitmap;
        }
    }
}
