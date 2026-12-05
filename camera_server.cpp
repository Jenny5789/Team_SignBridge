/*
 * SignBridge - C++ camera socket server
 * Camera frames are encoded as JPEG and sent to app_with_cpp.py.
 */

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
    #include <winsock2.h>
    #include <ws2tcpip.h>
    #pragma comment(lib, "ws2_32.lib")
#else
    #include <arpa/inet.h>
    #include <sys/socket.h>
    #include <unistd.h>
    #define closesocket close
    typedef int SOCKET;
    const int INVALID_SOCKET = -1;
#endif

const int CAMERA_ID = 0;
const int CAM_WIDTH = 640;
const int CAM_HEIGHT = 480;
const int PYTHON_PORT = 9999;
const char* PYTHON_HOST = "127.0.0.1";
const int JPEG_QUALITY = 70;

class FPSCounter {
    std::chrono::time_point<std::chrono::steady_clock> prev;
public:
    FPSCounter() : prev(std::chrono::steady_clock::now()) {}

    double update() {
        auto now = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(now - prev).count();
        prev = now;
        return (dt > 0.0) ? 1.0 / dt : 0.0;
    }
};

bool sendAll(SOCKET sock, const char* data, int size) {
    int sentTotal = 0;
    while (sentTotal < size) {
        int sent = send(sock, data + sentTotal, size - sentTotal, 0);
        if (sent <= 0) return false;
        sentTotal += sent;
    }
    return true;
}

bool sendFrame(SOCKET sock, const std::vector<uchar>& data) {
    uint32_t frameSize = htonl(static_cast<uint32_t>(data.size()));
    if (!sendAll(sock, reinterpret_cast<const char*>(&frameSize), 4)) return false;
    return sendAll(sock, reinterpret_cast<const char*>(data.data()), static_cast<int>(data.size()));
}

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "  SignBridge - C++ Camera Server" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "OpenCV version: " << CV_VERSION << std::endl;

#ifdef _WIN32
    WSADATA wsaData;
    if (WSAStartup(MAKEWORD(2, 2), &wsaData) != 0) {
        std::cerr << "[ERROR] WSAStartup failed" << std::endl;
        return 1;
    }
#endif

    // Windows??? DirectShow ???? ?? ?????.
    cv::VideoCapture cap;
    cap.open(CAMERA_ID, cv::CAP_DSHOW);
    if (!cap.isOpened()) {
        std::cout << "[WARN] CAP_DSHOW failed. Trying default camera backend..." << std::endl;
        cap.open(CAMERA_ID);
    }
    if (!cap.isOpened()) {
        std::cerr << "[ERROR] Cannot open camera" << std::endl;
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    cap.set(cv::CAP_PROP_FRAME_WIDTH, CAM_WIDTH);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT);
    std::cout << "[OK] Camera opened: "
              << static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH)) << "x"
              << static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT)) << std::endl;

    SOCKET sock = socket(AF_INET, SOCK_STREAM, 0);
    if (sock == INVALID_SOCKET) {
        std::cerr << "[ERROR] Socket create failed" << std::endl;
        cap.release();
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    sockaddr_in serverAddr{};
    serverAddr.sin_family = AF_INET;
    serverAddr.sin_port = htons(PYTHON_PORT);
    inet_pton(AF_INET, PYTHON_HOST, &serverAddr.sin_addr);

    std::cout << "Connecting to Python server " << PYTHON_HOST << ":" << PYTHON_PORT << "..." << std::endl;
    if (connect(sock, reinterpret_cast<sockaddr*>(&serverAddr), sizeof(serverAddr)) < 0) {
        std::cerr << "[ERROR] Cannot connect to Python server. Run app_with_cpp.py first." << std::endl;
        closesocket(sock);
        cap.release();
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    std::cout << "[OK] Connected to Python server" << std::endl;
    std::cout << "Press Ctrl+C to stop" << std::endl;

    cv::Mat frame;
    FPSCounter fpsCounter;
    int frameCount = 0;
    std::vector<int> encodeParams = {cv::IMWRITE_JPEG_QUALITY, JPEG_QUALITY};

    while (true) {
        if (!cap.read(frame) || frame.empty()) {
            std::cerr << "[ERROR] Failed to read camera frame" << std::endl;
            break;
        }

        cv::flip(frame, frame, 1);
        double fps = fpsCounter.update();
        frameCount++;

        cv::putText(frame, "FPS: " + std::to_string(static_cast<int>(fps)),
                    cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX,
                    0.8, cv::Scalar(0, 255, 100), 2);
        cv::putText(frame, "C++ OpenCV",
                    cv::Point(frame.cols - 150, 30), cv::FONT_HERSHEY_SIMPLEX,
                    0.6, cv::Scalar(0, 200, 255), 2);

        std::vector<uchar> buffer;
        if (!cv::imencode(".jpg", frame, buffer, encodeParams)) {
            std::cerr << "[ERROR] JPEG encode failed" << std::endl;
            break;
        }
        if (!sendFrame(sock, buffer)) {
            std::cerr << "[ERROR] Frame send failed" << std::endl;
            break;
        }

        if (frameCount % 30 == 0) {
            std::cout << "FPS: " << static_cast<int>(fps)
                      << " | Frames: " << frameCount << std::endl;
        }
    }

    closesocket(sock);
    cap.release();
#ifdef _WIN32
    WSACleanup();
#endif
    std::cout << "Done" << std::endl;
    return 0;
}
