#include <opencv2/core/core.hpp>




int main(int argc, char** argv)
{
    cv::Mat image = cv::imread(argv[1]);
    cv::namedWindow("First example in OpenCV");
    cv::imshow("First example in OpenCV", image);
    cv::waitKey(0);
    return 0;
}