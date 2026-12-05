package com.example.facedectappex;

import android.Manifest;
import android.content.pm.PackageManager;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.text.TextUtils;
import android.util.Size;
import android.view.View;
import android.widget.Button;
import android.widget.TextView;

import androidx.activity.EdgeToEdge;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageProxy;
import androidx.camera.core.Preview;
import androidx.camera.core.resolutionselector.AspectRatioStrategy;
import androidx.camera.core.resolutionselector.ResolutionSelector;
import androidx.camera.core.resolutionselector.ResolutionStrategy;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.content.ContextCompat;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;

import com.google.common.util.concurrent.ListenableFuture;

import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.imgproc.Imgproc;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Live camera face recognition: YuNet detects faces every (throttled) frame and
 * SFace matches them against the faces registered on the main screen.
 */
public class CameraActivity extends AppCompatActivity {

    static {
        System.loadLibrary("opencv_java5");
    }

    private static final double MATCH_THRESHOLD = 0.363;
    /** Similarity at or above which the "recognition succeeded" prompt plays. */
    private static final double SUCCESS_THRESHOLD = 0.6;
    /** Minimum time between processed frames, to bound CPU/battery use. */
    private static final long MIN_INTERVAL_MS = 120;

    private PreviewView previewView;
    private FaceOverlayView overlayView;
    private TextView statusText;
    private Button switchBtn;

    private Preview preview;
    private ImageAnalysis imageAnalysis;
    private boolean isFront = true;

    private FaceDetector faceDetector;
    private FaceRecognizer faceRecognizer;
    private FaceStore faceStore;
    private VoiceAnnouncer voice;

    private final ExecutorService analysisExecutor = Executors.newSingleThreadExecutor();
    private final ExecutorService modelExecutor = Executors.newSingleThreadExecutor();
    private final Handler main = new Handler(Looper.getMainLooper());
    private final AtomicBoolean processing = new AtomicBoolean(false);

    private volatile boolean modelsReady;
    private volatile long lastProcessedMs;

    private final ActivityResultLauncher<String> permissionLauncher =
            registerForActivityResult(new ActivityResultContracts.RequestPermission(), granted -> {
                if (granted) {
                    startCamera();
                } else {
                    statusText.setText(R.string.camera_permission_denied);
                }
            });

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        EdgeToEdge.enable(this);
        setContentView(R.layout.activity_camera);

        View root = findViewById(R.id.cameraRoot);
        ViewCompat.setOnApplyWindowInsetsListener(root, (v, insets) -> {
            Insets bars = insets.getInsets(WindowInsetsCompat.Type.systemBars());
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
            return insets;
        });

        previewView = findViewById(R.id.previewView);
        overlayView = findViewById(R.id.overlayView);
        statusText = findViewById(R.id.statusText);
        switchBtn = findViewById(R.id.switchBtn);

        previewView.setScaleType(PreviewView.ScaleType.FIT_CENTER);
        previewView.setImplementationMode(PreviewView.ImplementationMode.COMPATIBLE);

        faceStore = new FaceStore(this);
        voice = new VoiceAnnouncer(this);

        setupCameraAndAnalyzer();
        switchBtn.setOnClickListener(v -> {
            isFront = !isFront;
            overlayView.setResults(null, 0, 0, false);
            startCamera();
        });

        statusText.setText(R.string.camera_loading);
        loadModels();
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        analysisExecutor.shutdownNow();
        modelExecutor.shutdownNow();
        if (voice != null) {
            voice.shutdown();
        }
    }

    // ---------------------------------------------------------------- camera

    private void setupCameraAndAnalyzer() {
        ResolutionSelector previewSelector = new ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                .build();
        preview = new Preview.Builder().setResolutionSelector(previewSelector).build();

        ResolutionSelector analysisSelector = new ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                .setResolutionStrategy(new ResolutionStrategy(new Size(640, 480),
                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER))
                .build();
        imageAnalysis = new ImageAnalysis.Builder()
                .setResolutionSelector(analysisSelector)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build();
        imageAnalysis.setAnalyzer(analysisExecutor, this::analyze);

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                == PackageManager.PERMISSION_GRANTED) {
            startCamera();
        } else {
            permissionLauncher.launch(Manifest.permission.CAMERA);
        }
    }

    private void startCamera() {
        final ListenableFuture<ProcessCameraProvider> future =
                ProcessCameraProvider.getInstance(this);
        future.addListener(() -> {
            try {
                ProcessCameraProvider provider = future.get();
                CameraSelector selector;
                if (isFront && provider.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA)) {
                    selector = CameraSelector.DEFAULT_FRONT_CAMERA;
                } else if (provider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA)) {
                    selector = CameraSelector.DEFAULT_BACK_CAMERA;
                    isFront = false;
                } else {
                    statusText.setText(getString(R.string.camera_open_failed, "无可用摄像头"));
                    return;
                }

                preview.setSurfaceProvider(previewView.getSurfaceProvider());
                provider.unbindAll();
                provider.bindToLifecycle(this, selector, preview, imageAnalysis);
                if (modelsReady) {
                    statusText.setText(isFront ? R.string.camera_front : R.string.camera_back);
                }
            } catch (Exception e) {
                statusText.setText(getString(R.string.camera_open_failed, String.valueOf(e.getMessage())));
            }
        }, ContextCompat.getMainExecutor(this));
    }

    // ---------------------------------------------------------------- models

    private void loadModels() {
        modelExecutor.execute(() -> {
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
                    if (faceStore.size() == 0) {
                        statusText.setText(R.string.camera_no_store_faces);
                    } else {
                        statusText.setText(isFront ? R.string.camera_front : R.string.camera_back);
                    }
                });
            } catch (Throwable t) {
                main.post(() -> statusText.setText(
                        getString(R.string.models_failed, String.valueOf(t.getMessage()))));
            }
        });
    }

    // ------------------------------------------------------------ per-frame

    private void analyze(@NonNull ImageProxy image) {
        try {
            if (!modelsReady) {
                return;
            }
            long now = SystemClock.elapsedRealtime();
            if (now - lastProcessedMs < MIN_INTERVAL_MS) {
                return;
            }
            if (!processing.compareAndSet(false, true)) {
                return;
            }
            lastProcessedMs = now;
            try {
                processFrame(image);
            } catch (Throwable ignored) {
                // A bad frame should not kill the analyzer.
            } finally {
                processing.set(false);
            }
        } finally {
            image.close();
        }
    }

    private void processFrame(ImageProxy image) {
        Mat rgba = imageToRgba(image);
        int rotation = image.getImageInfo().getRotationDegrees();

        Mat upright = rgba;
        if (rotation == 90) {
            upright = new Mat();
            Core.rotate(rgba, upright, Core.ROTATE_90_CLOCKWISE);
        } else if (rotation == 180) {
            upright = new Mat();
            Core.rotate(rgba, upright, Core.ROTATE_180);
        } else if (rotation == 270) {
            upright = new Mat();
            Core.rotate(rgba, upright, Core.ROTATE_90_COUNTERCLOCKWISE);
        }

        Mat bgr = new Mat();
        Imgproc.cvtColor(upright, bgr, Imgproc.COLOR_RGBA2BGR);
        if (upright != rgba) {
            upright.release();
        }
        rgba.release();

        Mat faces = faceDetector.detect(bgr);
        int count = faces.rows();
        int imageWidth = bgr.cols();
        int imageHeight = bgr.rows();

        boolean recognize = faceStore.size() > 0;
        boolean success = false;
        float[] row = new float[15];
        List<FaceOverlayView.FaceBox> boxes = new ArrayList<>(count);
        List<String> names = new ArrayList<>();

        for (int i = 0; i < count; i++) {
            faces.get(i, 0, row);
            String label = null;
            if (recognize) {
                Mat faceRow = faces.row(i);
                Mat aligned = faceRecognizer.alignCrop(bgr, faceRow);
                Mat feature = faceRecognizer.feature(aligned);
                float[] vector = FaceRecognizer.toFloatArray(feature);
                aligned.release();
                feature.release();

                FaceStore.Match match = faceStore.bestMatch(vector, MATCH_THRESHOLD);
                if (match != null) {
                    label = String.format(Locale.US, "%s %.2f", match.name, match.score);
                    names.add(match.name);
                    if (match.score >= SUCCESS_THRESHOLD) {
                        success = true;
                    }
                } else {
                    label = getString(R.string.unknown);
                }
            }
            boxes.add(new FaceOverlayView.FaceBox(row[0], row[1], row[2], row[3], label));
        }
        faces.release();
        bgr.release();

        final List<FaceOverlayView.FaceBox> resultBoxes = boxes;
        final List<String> resultNames = names;
        final int width = imageWidth;
        final int height = imageHeight;
        final int faceCount = count;
        final boolean mirror = isFront;
        final boolean recognized = success;

        main.post(() -> {
            overlayView.setResults(resultBoxes, width, height, mirror);
            updateStatus(faceCount, resultNames);
            if (recognized) {
                voice.speakSuccess();
            }
        });
    }

    private void updateStatus(int count, List<String> names) {
        if (faceStore.size() == 0) {
            statusText.setText(count == 0
                    ? R.string.camera_no_face
                    : R.string.camera_no_store_faces);
            return;
        }
        if (count == 0) {
            statusText.setText(R.string.camera_no_face);
        } else if (!names.isEmpty()) {
            statusText.setText(getString(R.string.camera_detected_names, count,
                    TextUtils.join("，", names)));
        } else {
            statusText.setText(getString(R.string.camera_detected, count));
        }
    }

    // -------------------------------------------------------------- image IO

    private static Mat imageToRgba(ImageProxy image) {
        ImageProxy.PlaneProxy plane = image.getPlanes()[0];
        ByteBuffer buffer = plane.getBuffer();
        int width = image.getWidth();
        int height = image.getHeight();
        int rowStride = plane.getRowStride();
        int limit = buffer.limit();

        Mat rgba = new Mat(height, width, CvType.CV_8UC4);
        byte[] rowBytes = new byte[width * 4];
        for (int y = 0; y < height; y++) {
            int base = y * rowStride;
            if (base >= limit) {
                break;
            }
            buffer.position(base);
            int readable = Math.min(width * 4, limit - base);
            buffer.get(rowBytes, 0, readable);
            if (readable < width * 4) {
                Arrays.fill(rowBytes, readable, width * 4, (byte) 0);
            }
            rgba.put(y, 0, rowBytes);
        }
        return rgba;
    }
}
