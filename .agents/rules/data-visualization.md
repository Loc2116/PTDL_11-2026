---
trigger: model_decision
description: Quy chuẩn trực quan hóa dữ liệu và vẽ biểu đồ cho Pandas DataFrame, Series và notebook phân tích trong repo PTDL_11-2026.
---

# Quy Chuẩn Trực Quan Hóa Dữ Liệu (PTDL_11-2026)

- **Ưu tiên phương thức tích hợp sẵn:** Khi vẽ biểu đồ từ Pandas `DataFrame` hoặc `Series`, luôn ưu tiên dùng phương thức có sẵn như `df.plot()`, `df.plot.bar()`, `df.plot.hist()`, `df.plot.box()`, `df.plot.scatter()`, `df.plot.line()`, `df.plot.pie()`, `df.hist()`, `df.boxplot()`, `s.plot()`.
- **Thư viện ngoài khi cần thiết:** Chỉ dùng `matplotlib.pyplot` (`plt`) hoặc `seaborn` (`sns`) khi cấu trúc dữ liệu không hỗ trợ (như heatmap tương quan, violin plot, pair plot, kdeplot...) hoặc khi cần tùy biến subplot/bố cục nâng cao.
- **Giới hạn thư viện:** Không sử dụng `plotly` trừ khi người dùng yêu cầu đích danh.
- **Hoàn chỉnh hiển thị:** Luôn đặt đầy đủ `plt.title(...)`, `plt.xlabel(...)`, `plt.ylabel(...)` (khi phù hợp) và kết thúc bằng `plt.show()`, bám sát cấu trúc procedural `plt` trong [code_style.md](../../requirement/code_style.md).
