// ---------------------------------------------------------------------------
// ProcessRunner.h  -  start SimGL, read everything it prints (stdout + stderr) without blocking the GUI.
// Windows (CreateProcess + anonymous pipe) and POSIX (fork/exec + pipe). A reader thread splits the output into lines;
// the GUI thread drains them with poll() once per frame.
// ---------------------------------------------------------------------------
#pragma once

#include <atomic>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#else
  #include <fcntl.h>
  #include <limits.h>
  #include <signal.h>
  #include <sys/wait.h>
  #include <unistd.h>
#endif

namespace procrun {

// directory that contains the running executable ("" if it cannot be determined)
inline std::string selfExeDir()
{
#ifdef _WIN32
    wchar_t buf[MAX_PATH * 4];
    const DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD)(sizeof(buf) / sizeof(buf[0])));
    if (!n) return "";
    std::wstring w(buf, n);
    const size_t p = w.find_last_of(L"\\/");
    if (p != std::wstring::npos) w.resize(p);
    const int len = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s((size_t)len, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), &s[0], len, nullptr, nullptr);
    return s;
#else
    char buf[PATH_MAX];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return "";
    buf[n] = 0;
    std::string s(buf);
    const size_t p = s.find_last_of('/');
    return p == std::string::npos ? "" : s.substr(0, p);
#endif
}

class ProcessRunner
{
public:
    ~ProcessRunner() { stop(); }

    // args: command line arguments (without the program name). workDir: working directory of the child.
    bool start(const std::string& exe, const std::vector<std::string>& args, const std::string& workDir, std::string& err)
    {
        stop();
        exitCode_ = 0; readerDone_ = false;
#ifdef _WIN32
        auto widen = [](const std::string& s) {
            if (s.empty()) return std::wstring();
            const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
            std::wstring w((size_t)n, L'\0');
            MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), &w[0], n);
            return w;
        };
        auto quote = [&](const std::string& s) {
            std::wstring w = widen(s), r = L"\"";
            size_t bs = 0;
            for (wchar_t ch : w) {
                if (ch == L'\\') { ++bs; r += ch; continue; }
                if (ch == L'"')  { r.append(bs, L'\\'); r += L"\\\""; bs = 0; continue; }
                bs = 0; r += ch;
            }
            r.append(bs, L'\\');            // trailing backslashes must be doubled before the closing quote
            r += L"\"";
            return r;
        };
        SECURITY_ATTRIBUTES sa{ sizeof(sa), nullptr, TRUE };
        HANDLE rd = nullptr, wr = nullptr;
        if (!CreatePipe(&rd, &wr, &sa, 0)) { err = "CreatePipe failed"; return false; }
        SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
        HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);

        STARTUPINFOW si{}; si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdOutput = wr; si.hStdError = wr; si.hStdInput = nul;
        PROCESS_INFORMATION pi{};
        std::wstring cmd = quote(exe);
        for (const auto& a : args) { cmd += L" "; cmd += quote(a); }
        const std::wstring wd = widen(workDir);
        const BOOL ok = CreateProcessW(nullptr, &cmd[0], nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr,
                                       wd.empty() ? nullptr : wd.c_str(), &si, &pi);
        CloseHandle(wr);
        if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
        if (!ok) { CloseHandle(rd); err = "CreateProcess failed (error " + std::to_string(GetLastError()) + "): " + exe; return false; }
        CloseHandle(pi.hThread);
        hProc_ = pi.hProcess; hRead_ = rd;
#else
        int pfd[2];
        if (pipe(pfd) != 0) { err = "pipe failed"; return false; }
        const pid_t pid = fork();
        if (pid < 0) { close(pfd[0]); close(pfd[1]); err = "fork failed"; return false; }
        if (pid == 0) {
            dup2(pfd[1], 1); dup2(pfd[1], 2);
            close(pfd[0]); close(pfd[1]);
            if (!workDir.empty() && chdir(workDir.c_str()) != 0) _exit(126);
            std::vector<char*> av;
            av.push_back(const_cast<char*>(exe.c_str()));
            for (const auto& a : args) av.push_back(const_cast<char*>(a.c_str()));
            av.push_back(nullptr);
            execv(exe.c_str(), av.data());
            _exit(127);
        }
        close(pfd[1]);
        pid_ = pid; fdRead_ = pfd[0];
#endif
        started_ = true;
        th_ = std::thread([this] { readerLoop(); });
        return true;
    }

    // drains the lines received since the last call
    void poll(std::vector<std::string>& out)
    {
        std::lock_guard<std::mutex> lk(mu_);
        while (!q_.empty()) { out.push_back(std::move(q_.front())); q_.pop_front(); }
    }

    bool running()
    {
        if (!started_) return false;
#ifdef _WIN32
        if (WaitForSingleObject(hProc_, 0) == WAIT_TIMEOUT) return true;
        DWORD code = 0; GetExitCodeProcess(hProc_, &code); exitCode_ = (int)code;
        return false;
#else
        int st = 0;
        const pid_t r = waitpid(pid_, &st, WNOHANG);
        if (r == 0) return true;
        if (r == pid_) exitCode_ = WIFEXITED(st) ? WEXITSTATUS(st) : -WTERMSIG(st);
        return false;
#endif
    }

    // true once the process has ended AND everything it printed has been handed out by poll()
    bool finished()
    {
        if (!started_) return false;
        if (running() || !readerDone_) return false;
        std::lock_guard<std::mutex> lk(mu_);
        return q_.empty();
    }

    int exitCode() const { return exitCode_; }

    void stop()
    {
        if (!started_) return;
#ifdef _WIN32
        if (WaitForSingleObject(hProc_, 0) == WAIT_TIMEOUT) TerminateProcess(hProc_, 1);
#else
        int st = 0;
        if (waitpid(pid_, &st, WNOHANG) == 0) { kill(pid_, SIGTERM); waitpid(pid_, &st, 0); }
#endif
        if (th_.joinable()) th_.join();
#ifdef _WIN32
        if (hRead_) CloseHandle(hRead_);
        if (hProc_) CloseHandle(hProc_);
        hRead_ = hProc_ = nullptr;
#else
        if (fdRead_ >= 0) close(fdRead_);
        fdRead_ = -1; pid_ = -1;
#endif
        started_ = false;
    }

private:
    void push(std::string&& line)
    {
        std::lock_guard<std::mutex> lk(mu_);
        q_.push_back(std::move(line));
    }

    void readerLoop()
    {
        std::string acc;
        char buf[4096];
        for (;;) {
#ifdef _WIN32
            DWORD n = 0;
            if (!ReadFile(hRead_, buf, sizeof(buf), &n, nullptr) || n == 0) break;
#else
            const ssize_t n = read(fdRead_, buf, sizeof(buf));
            if (n <= 0) break;
#endif
            for (size_t i = 0; i < (size_t)n; ++i) {
                const char ch = buf[i];
                if (ch == '\n') { if (!acc.empty() && acc.back() == '\r') acc.pop_back(); push(std::move(acc)); acc.clear(); }
                else acc.push_back(ch);
            }
        }
        if (!acc.empty()) push(std::move(acc));
        readerDone_ = true;
    }

    std::mutex mu_;
    std::deque<std::string> q_;
    std::thread th_;
    std::atomic<bool> readerDone_{ false };
    int  exitCode_ = 0;
    bool started_ = false;
#ifdef _WIN32
    HANDLE hProc_ = nullptr, hRead_ = nullptr;
#else
    pid_t pid_ = -1;
    int   fdRead_ = -1;
#endif
};

} // namespace procrun
