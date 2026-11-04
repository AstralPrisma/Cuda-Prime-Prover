// SPDX-License-Identifier: MIT
#pragma once
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <share.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

// Full result JSON is appended to the log. An explicitly requested export is
// created exclusively, before testing, so existing evidence is never replaced.
class ResultOutput {
  std::filesystem::path log_path_, cert_path_;
  std::ofstream log_;
  FILE *cert_ = nullptr;

  static bool same(const std::filesystem::path &a,
                   const std::filesystem::path &b) {
    std::error_code ec;
    if (std::filesystem::equivalent(a, b, ec) && !ec)
      return true;
    return std::filesystem::weakly_canonical(a) ==
           std::filesystem::weakly_canonical(b);
  }
  static void parent(const std::filesystem::path &p) {
    if (!p.parent_path().empty())
      std::filesystem::create_directories(p.parent_path());
  }
  static FILE *exclusive(const std::filesystem::path &p) {
#ifdef _WIN32
    int fd = -1;
    int error =
        _wsopen_s(&fd, p.c_str(), _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY,
                  _SH_DENYRW, _S_IREAD | _S_IWRITE);
    if (error)
      throw std::runtime_error(
          "cannot create --output-cert (existing files are preserved): " +
          p.u8string());
    FILE *file = _fdopen(fd, "wb");
    if (!file)
      _close(fd);
#else
    int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0)
      throw std::runtime_error(
          "cannot create --output-cert (existing files are preserved): " +
          p.u8string());
    FILE *file = fdopen(fd, "wb");
    if (!file)
      ::close(fd);
#endif
    if (!file)
      throw std::runtime_error("cannot open --output-cert stream");
    return file;
  }

public:
  ResultOutput(const std::string &log_path, const std::string &cert_path,
               const std::vector<std::string> &inputs)
      : log_path_(std::filesystem::absolute(log_path).lexically_normal()) {
    if (!cert_path.empty())
      cert_path_ = std::filesystem::absolute(cert_path).lexically_normal();
    if (!cert_path_.empty() && same(log_path_, cert_path_))
      throw std::runtime_error(
          "--log and --output-cert must be different files");
    for (const auto &input : inputs)
      if (!input.empty()) {
        if (same(log_path_, input) ||
            (!cert_path_.empty() && same(cert_path_, input)))
          throw std::runtime_error("output path aliases an input file");
      }
    parent(log_path_);
    log_.open(log_path_, std::ios::binary | std::ios::app);
    if (!log_)
      throw std::runtime_error("cannot append result log: " +
                               log_path_.u8string());
    if (!cert_path_.empty()) {
      parent(cert_path_);
      cert_ = exclusive(cert_path_);
    }
  }
  ResultOutput(const ResultOutput &) = delete;
  ResultOutput &operator=(const ResultOutput &) = delete;
  ~ResultOutput() {
    if (cert_)
      std::fclose(cert_);
  }
  std::string log_path() const { return log_path_.u8string(); }
  std::string cert_path() const { return cert_path_.u8string(); }
  void save(const std::string &record) {
    const std::string line = record + "\n";
    // Persist the general log first: it still retains the result if an explicit
    // export runs out of space or is disconnected at the end of a long test.
    log_.write(line.data(), static_cast<std::streamsize>(line.size()));
    log_.flush();
    if (!log_)
      throw std::runtime_error("result log write failed: " + log_path());
    if (cert_ &&
        (std::fwrite(line.data(), 1, line.size(), cert_) != line.size() ||
         std::fflush(cert_) != 0))
      throw std::runtime_error(
          "--output-cert write failed; full result remains in " + log_path());
  }
};
