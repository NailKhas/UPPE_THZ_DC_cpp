#include "series.hpp"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace uppe_view {

TailReader::TailReader(std::filesystem::path path) : path_(std::move(path)) {}

void TailReader::set_path(std::filesystem::path path) {
  path_ = std::move(path);
  offset_ = 0;
  partial_.clear();
}

bool TailReader::read_lines(std::vector<std::string>& lines, bool& reset) {
  reset = false;
  if (path_.empty()) return false;
  HANDLE file = CreateFileW(path_.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file == INVALID_HANDLE_VALUE) return false;

  LARGE_INTEGER size{};
  if (!GetFileSizeEx(file, &size) || size.QuadPart < 0) {
    CloseHandle(file);
    return false;
  }
  const std::uint64_t current = static_cast<std::uint64_t>(size.QuadPart);
  if (current < offset_) {
    offset_ = 0;
    partial_.clear();
    reset = true;
  }
  if (current == offset_) {
    CloseHandle(file);
    return false;
  }

  LARGE_INTEGER position{};
  position.QuadPart = static_cast<LONGLONG>(offset_);
  if (!SetFilePointerEx(file, position, nullptr, FILE_BEGIN)) {
    CloseHandle(file);
    return false;
  }

  std::string added;
  added.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(current - offset_, 1u << 20)));
  char buffer[64 * 1024];
  std::uint64_t remaining = current - offset_;
  while (remaining > 0) {
    const DWORD wanted = static_cast<DWORD>(std::min<std::uint64_t>(remaining, sizeof buffer));
    DWORD got = 0;
    if (!ReadFile(file, buffer, wanted, &got, nullptr) || got == 0) break;
    added.append(buffer, buffer + got);
    offset_ += got;
    remaining -= got;
  }
  CloseHandle(file);
  if (added.empty()) return false;

  partial_ += added;
  std::size_t begin = 0;
  while (true) {
    const std::size_t end = partial_.find('\n', begin);
    if (end == std::string::npos) break;
    std::size_t length = end - begin;
    if (length && partial_[begin + length - 1] == '\r') --length;
    lines.emplace_back(partial_.substr(begin, length));
    begin = end + 1;
  }
  if (begin) partial_.erase(0, begin);
  return true;
}

namespace {

bool number(const char*& p, double& value) {
  while (*p == ' ' || *p == '\t') ++p;
  if (!*p) return false;
  errno = 0;
  char* end = nullptr;
  value = std::strtod(p, &end);
  if (end == p || errno == ERANGE || !std::isfinite(value)) return false;
  p = end;
  return true;
}

void parse_rows(const std::vector<std::string>& lines, std::vector<Row>& rows) {
  for (const std::string& line : lines) {
    Row row;
    if (parse_data_row(line, row)) rows.push_back(row);
  }
}

void parse_times(const std::vector<std::string>& lines, std::vector<double>& times) {
  for (const std::string& line : lines) {
    double seconds = 0.0;
    if (parse_step_time(line, seconds)) times.push_back(seconds);
  }
}

}  // namespace

bool parse_data_row(const std::string& line, Row& row) {
  const char* p = line.c_str();
  return number(p, row.z) && number(p, row.value);
}

bool parse_step_time(const std::string& line, double& seconds) {
  constexpr const char marker[] = "step time ";
  const std::size_t at = line.find(marker);
  if (at == std::string::npos) return false;
  const char* p = line.c_str() + at + sizeof(marker) - 1;
  return number(p, seconds) && seconds >= 0.0;
}

Telemetry::Telemetry(const std::filesystem::path& result_dir, const std::filesystem::path& log_path)
    : result_dir_(result_dir),
      imax_(result_dir / "res" / "Imax.dat"),
      nemax_(result_dir / "res" / "Nemax.dat"),
      den_(result_dir / "res" / "Den.dat"),
      log_(log_path) {}

void Telemetry::clear() {
  imax_rows_.clear();
  nemax_rows_.clear();
  den_rows_.clear();
  step_times_.clear();
  samples_.clear();
}

void Telemetry::ingest(TailReader& reader, std::vector<Row>& rows, bool& any_reset) {
  std::vector<std::string> lines;
  bool reset = false;
  reader.read_lines(lines, reset);
  any_reset = any_reset || reset;
  parse_rows(lines, rows);
}

bool Telemetry::poll() {
  const std::size_t old_size = samples_.size();
  const Sample old_last = samples_.empty() ? Sample{} : samples_.back();

  std::vector<std::string> ilines, nlines, dlines, llines;
  bool ir = false, nr = false, dr = false, lr = false;
  const bool changed = imax_.read_lines(ilines, ir) | nemax_.read_lines(nlines, nr) | den_.read_lines(dlines, dr) |
                       log_.read_lines(llines, lr);

  if (ir || nr || dr || lr) {
    const auto ip = imax_.path(), np = nemax_.path(), dp = den_.path(), lp = log_.path();
    clear();
    imax_.set_path(ip);
    nemax_.set_path(np);
    den_.set_path(dp);
    log_.set_path(lp);
    ilines.clear();
    nlines.clear();
    dlines.clear();
    llines.clear();
    imax_.read_lines(ilines, ir);
    nemax_.read_lines(nlines, nr);
    den_.read_lines(dlines, dr);
    log_.read_lines(llines, lr);
  }

  parse_rows(ilines, imax_rows_);
  parse_rows(nlines, nemax_rows_);
  parse_rows(dlines, den_rows_);
  parse_times(llines, step_times_);
  if (changed || ir || nr || dr || lr) rebuild();

  if (samples_.size() != old_size) return true;
  if (samples_.empty()) return false;
  const Sample& now = samples_.back();
  return now.z != old_last.z || now.imax != old_last.imax || now.nemax != old_last.nemax || now.den != old_last.den ||
         now.step_seconds != old_last.step_seconds;
}

void Telemetry::rebuild() {
  std::vector<Sample> complete;
  complete.reserve(std::min({imax_rows_.size(), nemax_rows_.size(), den_rows_.size(), step_times_.size()}));
  std::size_t i = 0, n = 0, d = 0, t = 0;
  while (i < imax_rows_.size() && n < nemax_rows_.size() && d < den_rows_.size() && t < step_times_.size()) {
    const double zi = imax_rows_[i].z, zn = nemax_rows_[n].z, zd = den_rows_[d].z;
    if (zi == zn && zi == zd) {
      complete.push_back(Sample{zi, imax_rows_[i].value, nemax_rows_[n].value, den_rows_[d].value, step_times_[t]});
      ++i;
      ++n;
      ++d;
      ++t;
      continue;
    }
    const double zmin = std::min({zi, zn, zd});
    if (zi == zmin) ++i;
    if (zn == zmin) ++n;
    if (zd == zmin) ++d;
  }
  samples_.swap(complete);
}

std::vector<Row> downsample(const std::vector<Row>& rows, int pixel_width) {
  if (pixel_width <= 0 || rows.empty()) return {};
  const std::size_t limit = static_cast<std::size_t>(pixel_width) * 2;
  if (rows.size() <= limit) return rows;

  std::vector<Row> out;
  out.reserve(limit + 2);
  for (int bucket = 0; bucket < pixel_width; ++bucket) {
    const std::size_t begin = static_cast<std::size_t>(bucket) * rows.size() / pixel_width;
    const std::size_t end = static_cast<std::size_t>(bucket + 1) * rows.size() / pixel_width;
    if (begin >= end) continue;
    std::size_t lo = begin, hi = begin;
    for (std::size_t k = begin + 1; k < end; ++k) {
      if (rows[k].value < rows[lo].value) lo = k;
      if (rows[k].value > rows[hi].value) hi = k;
    }
    if (lo == hi) {
      out.push_back(rows[lo]);
    } else if (lo < hi) {
      out.push_back(rows[lo]);
      out.push_back(rows[hi]);
    } else {
      out.push_back(rows[hi]);
      out.push_back(rows[lo]);
    }
  }
  return out;
}

}  // namespace uppe_view
