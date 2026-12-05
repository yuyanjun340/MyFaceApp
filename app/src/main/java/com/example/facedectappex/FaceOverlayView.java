package com.example.facedectappex;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.util.AttributeSet;
import android.view.View;

import java.util.List;

/**
 * Draws detected face boxes and recognition labels on top of the camera preview.
 * Results are given in the coordinate space of the upright analysis image; this
 * view maps them to its own bounds using the same FIT_CENTER scaling the
 * PreviewView uses, mirroring horizontally for the front camera.
 */
public class FaceOverlayView extends View {

    public static final class FaceBox {
        public final float x, y, w, h;
        public final String label;

        public FaceBox(float x, float y, float w, float h, String label) {
            this.x = x;
            this.y = y;
            this.w = w;
            this.h = h;
            this.label = label;
        }
    }

    private List<FaceBox> boxes;
    private int imageWidth;
    private int imageHeight;
    private boolean mirror;

    private final Paint boxPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint labelBg = new Paint(Paint.ANTI_ALIAS_FLAG);

    public FaceOverlayView(Context context) {
        this(context, null);
    }

    public FaceOverlayView(Context context, AttributeSet attrs) {
        super(context, attrs);
        boxPaint.setStyle(Paint.Style.STROKE);
        boxPaint.setColor(Color.GREEN);
        textPaint.setColor(Color.WHITE);
        labelBg.setColor(0xAA000000);
    }

    public void setResults(List<FaceBox> boxes, int imageWidth, int imageHeight, boolean mirror) {
        this.boxes = boxes;
        this.imageWidth = imageWidth;
        this.imageHeight = imageHeight;
        this.mirror = mirror;
        invalidate();
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        if (boxes == null || boxes.isEmpty() || imageWidth <= 0 || imageHeight <= 0) {
            return;
        }

        int viewWidth = getWidth();
        int viewHeight = getHeight();
        float scale = Math.min((float) viewWidth / imageWidth, (float) viewHeight / imageHeight);
        float offsetX = (viewWidth - imageWidth * scale) / 2f;
        float offsetY = (viewHeight - imageHeight * scale) / 2f;

        boxPaint.setStrokeWidth(Math.max(3f, viewWidth / 240f));
        textPaint.setTextSize(Math.max(28f, viewWidth / 28f));

        for (FaceBox box : boxes) {
            float boxX = mirror ? imageWidth - (box.x + box.w) : box.x;
            float left = offsetX + boxX * scale;
            float top = offsetY + box.y * scale;
            float right = left + box.w * scale;
            float bottom = top + box.h * scale;
            canvas.drawRect(left, top, right, bottom, boxPaint);

            if (box.label != null) {
                float textWidth = textPaint.measureText(box.label);
                float textHeight = textPaint.getTextSize();
                float top2 = Math.max(0f, top - textHeight - 8f);
                canvas.drawRect(left, top2, left + textWidth + 16f, top2 + textHeight + 10f, labelBg);
                canvas.drawText(box.label, left + 8f, top2 + textHeight + 2f, textPaint);
            }
        }
    }
}
