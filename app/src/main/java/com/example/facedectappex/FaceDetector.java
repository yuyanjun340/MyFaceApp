package com.example.facedectappex;

import org.opencv.core.Mat;
import org.opencv.core.Size;
import org.opencv.objdetect.FaceDetectorYN;

/**
 * Thin wrapper around OpenCV's YuNet face detector.
 */
public final class FaceDetector {

    private final FaceDetectorYN detector;

    public FaceDetector(String modelPath) {
        // model, config (unused for ONNX), input size (overwritten per image),
        // score threshold, NMS threshold, top-K.
        detector = FaceDetectorYN.create(modelPath, "", new Size(320, 320), 0.8f, 0.3f, 5000);
    }

    /**
     * Detects faces in a BGR image.
     *
     * @return an Nx15 CV_32F Mat; each row is
     * [x, y, w, h, rightEyeX, rightEyeY, leftEyeX, leftEyeY, noseX, noseY,
     * rightMouthX, rightMouthY, leftMouthX, leftMouthY, score].
     */
    public Mat detect(Mat bgr) {
        detector.setInputSize(new Size(bgr.cols(), bgr.rows()));
        Mat faces = new Mat();
        detector.detect(bgr, faces);
        return faces;
    }
}
