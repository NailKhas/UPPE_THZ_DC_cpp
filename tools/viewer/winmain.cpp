#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "series.hpp"

namespace {

namespace fs = std::filesystem;
using uppe_view::Row;
using uppe_view::Sample;

constexpr UINT_PTR kTimer = 1;
constexpr UINT kPollMs = 1000;
constexpr COLORREF kWindowBg = RGB(20, 24, 30);
constexpr COLORREF kChartBg = RGB(12, 38, 35);
constexpr COLORREF kGrid = RGB(31, 74, 67);
constexpr COLORREF kLine = RGB(74, 218, 180);
constexpr COLORREF kText = RGB(225, 235, 232);
constexpr COLORREF kMuted = RGB(145, 169, 164);

struct App {
  std::unique_ptr<uppe_view::Telemetry> telemetry;
  HFONT font = nullptr;
  HFONT small_font = nullptr;
};

std::vector<std::wstring> command_line() {
  std::vector<std::wstring> args;
  const wchar_t* p = GetCommandLineW();
  while (*p) {
    while (*p == L' ' || *p == L'\t') ++p;
    if (!*p) break;
    std::wstring arg;
    bool quoted = false;
    while (*p && (quoted || (*p != L' ' && *p != L'\t'))) {
      if (*p == L'"') {
        quoted = !quoted;
        ++p;
      } else {
        arg.push_back(*p++);
      }
    }
    args.push_back(std::move(arg));
  }
  return args;
}

fs::path executable_dir() {
  std::wstring buffer(32768, L'\0');
  const DWORD n = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
  buffer.resize(n);
  return fs::path(buffer).parent_path();
}

bool file_time(const fs::path& path, FILETIME& time) {
  WIN32_FILE_ATTRIBUTE_DATA data{};
  if (!GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &data)) return false;
  time = data.ftLastWriteTime;
  return true;
}

fs::path newest_result(const fs::path& base) {
  fs::path best;
  FILETIME best_time{};
  WIN32_FIND_DATAW data{};
  const fs::path mask = base / L"*";
  HANDLE search = FindFirstFileW(mask.c_str(), &data);
  if (search != INVALID_HANDLE_VALUE) {
    do {
      if (!(data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || data.cFileName[0] == L'.') continue;
      const fs::path candidate = base / data.cFileName;
      FILETIME current{};
      if (!file_time(candidate / L"res" / L"Imax.dat", current)) continue;
      if (best.empty() || CompareFileTime(&current, &best_time) > 0) {
        best = candidate;
        best_time = current;
      }
    } while (FindNextFileW(search, &data));
    FindClose(search);
  }
  return best.empty() ? base / L"optical-survey" : best;
}

fs::path normalize_result(fs::path path) {
  if (path.filename() == L"res") path = path.parent_path();
  if (path.is_relative()) path = executable_dir() / path;
  return path.lexically_normal();
}

fs::path matching_log(const fs::path& result) {
  return result.parent_path() / (result.filename().wstring() + L".log");
}

std::wstring compact(double value) {
  wchar_t text[64];
  const double a = std::fabs(value);
  if ((a != 0.0 && a < 1e-3) || a >= 1e5)
    std::swprintf(text, 64, L"%.4e", value);
  else
    std::swprintf(text, 64, L"%.5g", value);
  return text;
}

void text(HDC dc, const std::wstring& value, RECT rect, UINT format, COLORREF color) {
  SetTextColor(dc, color);
  DrawTextW(dc, value.c_str(), static_cast<int>(value.size()), &rect, format | DT_NOPREFIX);
}

std::vector<Row> values(const std::vector<Sample>& samples, int which) {
  std::vector<Row> rows;
  rows.reserve(samples.size());
  for (const Sample& s : samples) {
    double value = 0.0;
    if (which == 0) value = s.imax;
    if (which == 1) value = s.nemax;
    if (which == 2) value = s.den;
    if (which == 3) value = s.step_seconds;
    rows.push_back(Row{s.z, value});
  }
  return rows;
}

void draw_chart(HDC dc, RECT box, const wchar_t* name, const std::vector<Row>& all, double xmin, double xmax,
                HFONT font, HFONT small_font) {
  HBRUSH background = CreateSolidBrush(kChartBg);
  FillRect(dc, &box, background);
  DeleteObject(background);

  HPEN grid = CreatePen(PS_SOLID, 1, kGrid);
  HGDIOBJ old_pen = SelectObject(dc, grid);
  for (int i = 1; i < 10; ++i) {
    const int x = box.left + i * (box.right - box.left) / 10;
    MoveToEx(dc, x, box.top, nullptr);
    LineTo(dc, x, box.bottom);
  }
  for (int i = 1; i < 4; ++i) {
    const int y = box.top + i * (box.bottom - box.top) / 4;
    MoveToEx(dc, box.left, y, nullptr);
    LineTo(dc, box.right, y);
  }
  SelectObject(dc, old_pen);
  DeleteObject(grid);

  double ymax = 0.0;
  for (const Row& row : all)
    if (std::isfinite(row.value)) ymax = std::max(ymax, row.value);
  if (!(ymax > 0.0)) ymax = 1.0;
  else ymax *= 1.08;

  RECT title{box.left + 7, box.top + 4, box.right - 7, box.top + 24};
  SelectObject(dc, font);
  const std::wstring current = all.empty() ? std::wstring(name) + L" — waiting" : std::wstring(name) + L"   " + compact(all.back().value);
  text(dc, current, title, DT_LEFT | DT_SINGLELINE | DT_VCENTER, kText);

  SelectObject(dc, small_font);
  RECT max_rect{box.right - 130, box.top + 3, box.right - 6, box.top + 20};
  text(dc, compact(ymax), max_rect, DT_RIGHT | DT_SINGLELINE, kMuted);
  RECT zero_rect{box.right - 80, box.bottom - 18, box.right - 6, box.bottom - 2};
  text(dc, L"0", zero_rect, DT_RIGHT | DT_SINGLELINE, kMuted);

  const RECT plot{box.left + 2, box.top + 27, box.right - 2, box.bottom - 19};
  if (all.size() >= 2 && plot.right > plot.left && plot.bottom > plot.top && xmax > xmin) {
    const std::vector<Row> rows = uppe_view::downsample(all, plot.right - plot.left);
    std::vector<POINT> points;
    points.reserve(rows.size());
    for (const Row& row : rows) {
      const double xf = (row.z - xmin) / (xmax - xmin);
      const double yf = std::clamp(row.value / ymax, 0.0, 1.0);
      points.push_back(POINT{plot.left + static_cast<LONG>(xf * (plot.right - plot.left)),
                             plot.bottom - static_cast<LONG>(yf * (plot.bottom - plot.top))});
    }
    HPEN line = CreatePen(PS_SOLID, 2, kLine);
    old_pen = SelectObject(dc, line);
    Polyline(dc, points.data(), static_cast<int>(points.size()));
    SelectObject(dc, old_pen);
    DeleteObject(line);
  }

  RECT left_z{box.left + 6, box.bottom - 18, box.left + 130, box.bottom - 2};
  RECT right_z{box.right - 180, box.bottom - 18, box.right - 6, box.bottom - 2};
  text(dc, L"z " + compact(xmin) + L" cm", left_z, DT_LEFT | DT_SINGLELINE, kMuted);
  text(dc, compact(xmax) + L" cm", right_z, DT_RIGHT | DT_SINGLELINE, kMuted);
}

void paint(HWND window, App& app) {
  PAINTSTRUCT ps{};
  HDC target = BeginPaint(window, &ps);
  RECT client{};
  GetClientRect(window, &client);
  HDC dc = CreateCompatibleDC(target);
  HBITMAP bitmap = CreateCompatibleBitmap(target, std::max(1L, client.right), std::max(1L, client.bottom));
  HGDIOBJ old_bitmap = SelectObject(dc, bitmap);
  HBRUSH window_bg = CreateSolidBrush(kWindowBg);
  FillRect(dc, &client, window_bg);
  DeleteObject(window_bg);
  SetBkMode(dc, TRANSPARENT);

  const std::vector<Sample>& samples = app.telemetry->samples();
  SelectObject(dc, app.font);
  RECT header{10, 5, client.right - 10, 31};
  std::wstring heading = L"UPPE live — " + app.telemetry->result_dir().filename().wstring();
  if (!samples.empty()) heading += L"     z = " + compact(samples.back().z) + L" cm";
  text(dc, heading, header, DT_LEFT | DT_SINGLELINE | DT_VCENTER, kText);

  const int top = 34;
  const int gap = 6;
  const int available = std::max(0, static_cast<int>(client.bottom) - top - 8 - gap * 3);
  const int height = available / 4;
  const double xmin = samples.empty() ? 0.0 : samples.front().z;
  const double xmax = samples.size() < 2 ? xmin + 1.0 : samples.back().z;
  constexpr const wchar_t* names[] = {L"I_max(z)", L"Ne_max(z)", L"Den(z)", L"step time(z), s"};
  for (int chart = 0; chart < 4; ++chart) {
    RECT box{8, top + chart * (height + gap), client.right - 8, top + chart * (height + gap) + height};
    draw_chart(dc, box, names[chart], values(samples, chart), xmin, xmax, app.font, app.small_font);
  }

  BitBlt(target, 0, 0, client.right, client.bottom, dc, 0, 0, SRCCOPY);
  SelectObject(dc, old_bitmap);
  DeleteObject(bitmap);
  DeleteDC(dc);
  EndPaint(window, &ps);
}

LRESULT CALLBACK window_proc(HWND window, UINT message, WPARAM wparam, LPARAM lparam) {
  App* app = reinterpret_cast<App*>(GetWindowLongPtrW(window, GWLP_USERDATA));
  if (message == WM_NCCREATE) {
    const auto* create = reinterpret_cast<CREATESTRUCTW*>(lparam);
    app = static_cast<App*>(create->lpCreateParams);
    SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(app));
  }
  switch (message) {
    case WM_CREATE:
      SetTimer(window, kTimer, kPollMs, nullptr);
      return 0;
    case WM_TIMER:
      if (app && app->telemetry->poll()) InvalidateRect(window, nullptr, FALSE);
      return 0;
    case WM_SIZE:
      InvalidateRect(window, nullptr, FALSE);
      return 0;
    case WM_ERASEBKGND:
      return 1;
    case WM_PAINT:
      if (app) paint(window, *app);
      return 0;
    case WM_DESTROY:
      KillTimer(window, kTimer);
      PostQuitMessage(0);
      return 0;
    default:
      return DefWindowProcW(window, message, wparam, lparam);
  }
}

bool self_check() {
  Row row;
  double seconds = 0.0;
  if (!uppe_view::parse_data_row(" 24.18 1.25e-3 9", row) || row.z != 24.18 || row.value != 1.25e-3) return false;
  if (!uppe_view::parse_step_time(" step time 2.375 s", seconds) || seconds != 2.375) return false;
  std::vector<Row> rows;
  for (int i = 0; i < 100; ++i) rows.push_back(Row{static_cast<double>(i), static_cast<double>(i % 7)});
  if (uppe_view::downsample(rows, 10).size() > 20) return false;

  HDC dc = CreateCompatibleDC(nullptr);
  if (!dc) return false;
  BITMAPINFO info{};
  info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
  info.bmiHeader.biWidth = 64;
  info.bmiHeader.biHeight = -64;
  info.bmiHeader.biPlanes = 1;
  info.bmiHeader.biBitCount = 32;
  info.bmiHeader.biCompression = BI_RGB;
  void* pixels = nullptr;
  HBITMAP bitmap = CreateDIBSection(dc, &info, DIB_RGB_COLORS, &pixels, nullptr, 0);
  if (!bitmap) {
    DeleteDC(dc);
    return false;
  }
  HGDIOBJ old = SelectObject(dc, bitmap);
  POINT points[] = {{0, 63}, {32, 0}, {63, 63}};
  const BOOL ok = Polyline(dc, points, 3);
  SelectObject(dc, old);
  DeleteObject(bitmap);
  DeleteDC(dc);
  return ok != FALSE && pixels != nullptr;
}

}  // namespace

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int show) {
  const std::vector<std::wstring> args = command_line();
  if (args.size() > 1 && args[1] == L"--self-check") return self_check() ? 0 : 1;

  SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
  SetProcessDPIAware();
  const fs::path result = args.size() > 1 ? normalize_result(args[1]) : newest_result(executable_dir());
  const fs::path log = args.size() > 2 ? fs::path(args[2]) : matching_log(result);

  App app;
  app.telemetry = std::make_unique<uppe_view::Telemetry>(result, log);
  app.telemetry->poll();
  app.font = CreateFontW(-17, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
                         CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
  app.small_font = CreateFontW(-13, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
                               CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");

  const wchar_t* class_name = L"UPPELiveViewer";
  WNDCLASSEXW wc{};
  wc.cbSize = sizeof wc;
  wc.lpfnWndProc = window_proc;
  wc.hInstance = instance;
  wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
  wc.hbrBackground = nullptr;
  wc.lpszClassName = class_name;
  if (!RegisterClassExW(&wc)) return 1;

  const std::wstring title = L"UPPE live viewer — " + result.filename().wstring();
  HWND window = CreateWindowExW(0, class_name, title.c_str(), WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, 1100,
                                820, nullptr, nullptr, instance, &app);
  if (!window) return 1;
  ShowWindow(window, show);
  UpdateWindow(window);

  MSG message{};
  while (GetMessageW(&message, nullptr, 0, 0) > 0) {
    TranslateMessage(&message);
    DispatchMessageW(&message);
  }
  DeleteObject(app.font);
  DeleteObject(app.small_font);
  return static_cast<int>(message.wParam);
}
