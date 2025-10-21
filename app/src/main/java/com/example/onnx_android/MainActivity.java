package com.example.onnx_android;

import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;

import android.Manifest;
import android.content.pm.PackageManager;
import android.content.res.AssetManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.os.Bundle;
import android.widget.ImageView;
import android.widget.TextView;
import android.widget.Toast;

import com.example.onnx_android.databinding.ActivityMainBinding;

public class MainActivity extends AppCompatActivity {

    // Used to load the 'onnx_android' library on application startup.
    static {
        System.loadLibrary("image_classification");
        System.loadLibrary("depth_estimation"); // Load the new native library
    }

    private ActivityMainBinding binding;
    private static final int STORAGE_PERMISSION_REQUEST = 100;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        binding = ActivityMainBinding.inflate(getLayoutInflater());
        setContentView(binding.getRoot());

        ImageView depthImageView = new ImageView(this);
        binding.getRoot().addView(depthImageView); // Add the ImageView to the layout

        // 检查并请求存储权限
        if (!checkStoragePermissions()) {
            requestStoragePermissions();
            return;
        }

        // 如果权限已经获得，直接运行主逻辑
        runMainLogic();

    }

    /**
     * A native method that is implemented by the 'onnx_android' native library,
     * which is packaged with this application.
     */
    public native String classification(Bitmap bitmap, AssetManager assetManager);

    public native String depthEstimation(Bitmap bitmap, AssetManager assetManager); // Declare the new native method
    public native void releaseDepthModel(); // 释放模型资源

    // 权限检查和请求方法
    private boolean checkStoragePermissions() {
        return ContextCompat.checkSelfPermission(this, Manifest.permission.WRITE_EXTERNAL_STORAGE) 
               == PackageManager.PERMISSION_GRANTED;
    }

    private void requestStoragePermissions() {
        ActivityCompat.requestPermissions(this,
            new String[]{
                Manifest.permission.WRITE_EXTERNAL_STORAGE,
                Manifest.permission.READ_EXTERNAL_STORAGE
            },
            STORAGE_PERMISSION_REQUEST);
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        
        if (requestCode == STORAGE_PERMISSION_REQUEST) {
            if (grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                Toast.makeText(this, "存储权限已授予", Toast.LENGTH_SHORT).show();
                // 权限获得后重新执行主要逻辑
                runMainLogic();
            } else {
                Toast.makeText(this, "需要存储权限才能保存文件到Download目录", Toast.LENGTH_LONG).show();
                // 即使没有权限也可以运行，但文件会保存到应用私有目录
                runMainLogic();
            }
        }
    }

    private void runMainLogic() {
        TextView tv = binding.sampleText;
        try {
            // 从 assets 加载 two_cat.jpg
            AssetManager assetManager = getAssets();
            Bitmap bitmap = BitmapFactory.decodeStream(assetManager.open("two_cat.png"));

            if (bitmap != null) {
                long startTime = System.currentTimeMillis(); // 记录开始时间

                // 调用 JNI 函数
                String result = classification(bitmap, assetManager);

                long endTime = System.currentTimeMillis(); // 记录结束时间
                long duration = endTime - startTime; // 计算耗时（毫秒）

                // 将耗时信息添加到结果字符串中
                String resultWithDuration = result + "\nInference time: " + duration + " ms";

                tv.setText(resultWithDuration);

                startTime = System.currentTimeMillis(); // 记录开始时间
                // 调用新的 depthEstimation JNI 方法
                String depthResult = depthEstimation(bitmap, assetManager);
                endTime = System.currentTimeMillis(); // 记录结束时间
                duration = endTime - startTime; // 计算耗时（毫秒）
                tv.append("\n" + depthResult + "m \n Inference time: " + duration + " ms");


                startTime = System.currentTimeMillis(); // 记录开始时间
                // 调用新的 depthEstimation JNI 方法
                depthResult = depthEstimation(bitmap, assetManager);
                endTime = System.currentTimeMillis(); // 记录结束时间
                duration = endTime - startTime; // 计算耗时（毫秒）
                tv.append("\n" + "infer again " + depthResult + "m \n Inference time: " + duration + " ms");

                // 测试释放与重建
                testReleaseDepthModel(bitmap, assetManager, tv);
            } else {
                tv.setText("Failed to load bitmap from assets");
            }
        } catch (Exception e) {
            e.printStackTrace();
            tv.setText("Error: " + e.getMessage());
        }
    }

    // 测试：释放后再次推理（第一次重新加载模型耗时应显著增加）
    private void testReleaseDepthModel(Bitmap bitmap, AssetManager assetManager, TextView tv) {
        try {
            tv.append("\n-- Release model and re-infer test --");
            releaseDepthModel();
            long start = System.currentTimeMillis();
            String depth1 = depthEstimation(bitmap, assetManager); // 触发重新加载
            long first = System.currentTimeMillis() - start;
            start = System.currentTimeMillis();
            String depth2 = depthEstimation(bitmap, assetManager); // 已缓存
            long second = System.currentTimeMillis() - start;
            tv.append("\nAfter release first infer: " + depth1 + " ms=" + first);
            tv.append("\nAfter release second infer: " + depth2 + " ms=" + second);
        } catch (Exception e) {
            tv.append("\nRelease test error: " + e.getMessage());
        }
    }
}