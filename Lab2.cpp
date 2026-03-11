#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <iostream>
#include <string>

// ==========================================================================
// Real-time parameterized edge detection pipeline
// Adjust parameters live using trackbars.
//
// Usage:  ./Lab2 <image_path>
// Controls (trackbars in "Parameters" window):
//   Blur size  — Gaussian kernel size (always kept odd)
//   Sigma x10  — Gaussian sigma * 10  (e.g. 15 = sigma 1.5)
//   Sobel idx  — 0→k=1  1→k=3  2→k=5  3→k=7
//   Threshold  — gradient magnitude threshold (0-255)
// Press 's' to save current results, ESC/q to quit.
// ==========================================================================

// ------------------------------------------------------------------
// Global state shared between main and the trackbar callback
// ------------------------------------------------------------------
struct PipelineState {
    cv::Mat   src_gray;      // grayscale input (fixed)
    cv::Mat   original;      // original colour image
    // trackbar values
    int blur_size = 5;       // kernel size (will be forced odd)
    int sigma10   = 15;      // sigma * 10
    int sobel_idx = 1;       // index into {1,3,5,7}
    int threshold = 50;
    // panel strip height
    int panelH = 300;
} g;

static const int SOBEL_KSIZES[] = {1, 3, 5, 7};

// ------------------------------------------------------------------
// Core pipeline — runs every time a trackbar changes
// ------------------------------------------------------------------
void runPipeline(int /*unused*/, void* /*unused*/)
{
    // Force blur_size to be a positive odd number
    int ksize = g.blur_size * 2 + 1;   // trackbar 0-14 → ksize 1,3,5,...,29
    double sigma = g.sigma10 / 10.0;
    int sobelK   = SOBEL_KSIZES[g.sobel_idx];

    // Step 2 — Gaussian blur
    cv::Mat blurred;
    cv::GaussianBlur(g.src_gray, blurred, cv::Size(ksize, ksize), sigma);

    // Step 3 — Sobel gradient magnitude
    cv::Mat gx, gy, agx, agy, gradient;
    cv::Sobel(blurred, gx, CV_16S, 1, 0, sobelK);
    cv::Sobel(blurred, gy, CV_16S, 0, 1, sobelK);
    cv::convertScaleAbs(gx, agx);
    cv::convertScaleAbs(gy, agy);
    cv::addWeighted(agx, 0.5, agy, 0.5, 0, gradient);

    // Step 4 — Threshold
    cv::Mat edges;
    cv::threshold(gradient, edges, g.threshold, 255, cv::THRESH_BINARY);

    // Build labelled side-by-side strip
    auto resizeH = [&](const cv::Mat& s) -> cv::Mat {
        int W = static_cast<int>(s.cols * (g.panelH / (double)s.rows));
        cv::Mat d; cv::resize(s, d, cv::Size(W, g.panelH));
        if (d.channels() == 1) cv::cvtColor(d, d, cv::COLOR_GRAY2BGR);
        return d;
    };

    std::vector<cv::Mat> panels = {
        resizeH(g.original), resizeH(g.src_gray),
        resizeH(blurred),    resizeH(gradient), resizeH(edges)
    };
    std::vector<std::string> labels = {
        "Step 0: Original",
        "Step 1: Grayscale",
        "Step 2: Gaussian k=" + std::to_string(ksize) + " s=" + std::to_string(sigma).substr(0,4),
        "Step 3: Sobel k=" + std::to_string(sobelK),
        "Step 4: Edges t=" + std::to_string(g.threshold)
    };

    std::vector<cv::Mat> labelled;
    for (size_t i = 0; i < panels.size(); ++i) {
        cv::Mat bar(28, panels[i].cols, CV_8UC3, cv::Scalar(30, 30, 30));
        cv::putText(bar, labels[i], cv::Point(4, 19),
                    cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(200, 230, 255), 1);
        cv::Mat combined;
        cv::vconcat(panels[i], bar, combined);
        labelled.push_back(combined);
    }
    cv::Mat strip;
    cv::hconcat(labelled, strip);

    cv::imshow("Step 2 - Gaussian Blur",  blurred);
    cv::imshow("Step 3 - Sobel Gradient", gradient);
    cv::imshow("Step 4 - Edges",          edges);
    cv::imshow("All Steps",               strip);
}

static const char* KEYS =
    "{help h usage   |        | Print this help message            }"
    "{@image         |        | Path to input image (required)     }";

int main(int argc, char** argv)
{
    cv::CommandLineParser parser(argc, argv, KEYS);
    parser.about("Real-time Edge Detection Pipeline — Lab 2");
    if (parser.has("help") || !parser.has("@image")) {
        parser.printMessage();
        return 0;
    }

    std::string imagePath = parser.get<std::string>("@image");
    if (!parser.check()) { parser.printErrors(); return -1; }

    // ------------------------------------------------------------------
    // Load image and compute fixed steps (0 and 1)
    // ------------------------------------------------------------------
    g.original = cv::imread(imagePath);
    if (g.original.empty()) {
        std::cerr << "Error: could not load: " << imagePath << std::endl;
        return -1;
    }
    cv::cvtColor(g.original, g.src_gray, cv::COLOR_BGR2GRAY);

    std::cout << "Controls: move sliders to update in real-time." << std::endl;
    std::cout << "Press 's' to save current results, ESC or 'q' to quit." << std::endl;

    // ------------------------------------------------------------------
    // Create windows
    // ------------------------------------------------------------------
    cv::namedWindow("Parameters",              cv::WINDOW_NORMAL);
    cv::namedWindow("Step 0 - Original",       cv::WINDOW_AUTOSIZE);
    cv::namedWindow("Step 1 - Grayscale",      cv::WINDOW_AUTOSIZE);
    cv::namedWindow("Step 2 - Gaussian Blur",  cv::WINDOW_AUTOSIZE);
    cv::namedWindow("Step 3 - Sobel Gradient", cv::WINDOW_AUTOSIZE);
    cv::namedWindow("Step 4 - Edges",          cv::WINDOW_AUTOSIZE);
    cv::namedWindow("All Steps",               cv::WINDOW_AUTOSIZE);

    // Show fixed steps immediately
    cv::imshow("Step 0 - Original",  g.original);
    cv::imshow("Step 1 - Grayscale", g.src_gray);

    // ------------------------------------------------------------------
    // Trackbars (all in "Parameters" window)
    //   blur_size: 0-14 → kernel = 2*val+1  (1,3,5,...,29)
    //   sigma10  : 1-50 → sigma = val/10.0  (0.1 .. 5.0)
    //   sobel_idx: 0-3  → ksize in {1,3,5,7}
    //   threshold: 0-255
    // ------------------------------------------------------------------
    cv::createTrackbar("Blur size (2n+1)",       "Parameters", &g.blur_size,  14,  runPipeline);
    cv::createTrackbar("Sigma x10",              "Parameters", &g.sigma10,    50,  runPipeline);
    cv::createTrackbar("Sobel (0=1 1=3 2=5 3=7)","Parameters", &g.sobel_idx,  3,  runPipeline);
    cv::createTrackbar("Threshold",              "Parameters", &g.threshold, 255,  runPipeline);

    // Set initial sensible values
    cv::setTrackbarPos("Blur size (2n+1)",        "Parameters", 2);   // k=5
    cv::setTrackbarPos("Sigma x10",               "Parameters", 15);  // sigma=1.5
    cv::setTrackbarPos("Sobel (0=1 1=3 2=5 3=7)", "Parameters", 1);  // k=3
    cv::setTrackbarPos("Threshold",               "Parameters", 70);

    // Run once with initial values
    runPipeline(0, nullptr);

    // ------------------------------------------------------------------
    // Event loop
    // ------------------------------------------------------------------
    while (true) {
        int key = cv::waitKey(30);
        if (key == 27 || key == 'q') break;  // ESC or q → quit

        if (key == 's') {   // 's' → save current state to disk
            int ksize  = g.blur_size * 2 + 1;
            double sig = g.sigma10 / 10.0;
            int sobelK = SOBEL_KSIZES[g.sobel_idx];

            cv::Mat blurred, gx, gy, agx, agy, gradient, edges;
            cv::GaussianBlur(g.src_gray, blurred, cv::Size(ksize, ksize), sig);
            cv::Sobel(blurred, gx, CV_16S, 1, 0, sobelK);
            cv::Sobel(blurred, gy, CV_16S, 0, 1, sobelK);
            cv::convertScaleAbs(gx, agx); cv::convertScaleAbs(gy, agy);
            cv::addWeighted(agx, 0.5, agy, 0.5, 0, gradient);
            cv::threshold(gradient, edges, g.threshold, 255, cv::THRESH_BINARY);

            cv::imwrite("step0_original.png",  g.original);
            cv::imwrite("step1_grayscale.png", g.src_gray);
            cv::imwrite("step2_blurred.png",   blurred);
            cv::imwrite("step3_gradient.png",  gradient);
            cv::imwrite("step4_edges.png",     edges);
            std::cout << "Saved — k=" << ksize << " sigma=" << sig
                      << " sobel=" << sobelK << " thresh=" << g.threshold << std::endl;
        }
    }

    return 0;
}
