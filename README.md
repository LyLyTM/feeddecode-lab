# feeddecode-lab — giải mã năng lượng tự do (FEED) so với điểm yên ngựa: entropy suy biến cứu gần hết, chất lượng proposal mới là nút thắt

Mô phỏng chính xác quy mô nhỏ bài toán của **FEED: free energy
estimator for decoding qLDPC codes under circuit-level noise**
(Mingxin He, Yingfei Gu, Chao Xu,
[arXiv:2612.35012](https://arxiv.org/abs/2612.35012), nộp
21/12/2026). Chỉ đọc abstract nên đây là **tái dựng tường minh**,
không phải tái lập bài báo. Abstract công bố: decoder tối ưu cộng xác
suất mọi cấu hình fault trong từng lớp logic — tức chọn lớp có năng
lượng tự do thấp nhất; ở p vài phần mười phần trăm, nhiệt độ hiệu
dụng `T_eff = 1/ln[(1-p)/p]` nhỏ nên FEED xấp xỉ năng lượng tự do
bằng năng lượng điểm yên ngựa (cấu hình thấp nhất) cộng entropy dao
động năng lượng thấp quanh nó, tìm yên ngựa bằng greedy descent trong
lớp, áp lên cấu hình BP-OSD restart với prior nhiễu (perturbed
BP-FEED); trên mã bivariate bicycle [[144,12,12]] và [[288,12,18]]
dưới nhiễu mức mạch, tỉ lệ lỗi logic thấp hơn decoder tốt nhất trong
BP-OSD/Relay-BP/Tesseract 1,4 đến hơn 10 lần và nhanh hơn cả ba (số
liệu tác giả công bố, chưa tái lập ở đây — mã 144/288 qubit quá lớn
cho oracle vét cạn).

Mô hình ở đây: mã CSS trừu tượng cho bởi hàng kiểm tra `H` và hàng
logic `L` trên GF(2); lỗi `e` có syndrome `s = He`, lớp logic
`l = Le`, xác suất tỉ lệ `q^|e|` với `q = p/(1-p)`. Năng lượng tự do
chính xác từng lớp `F(s,l) = -ln Σ q^|e|` tính bằng liệt kê Gray-code
toàn bộ `2^n` cấu hình (n ≤ 24) hoặc DP trên vị trí fault/qubit, nên
tỉ lệ lỗi logic (LER) là kỳ vọng chính xác trên mọi syndrome, không
phải Monte Carlo (trừ bảng descent). Ước lượng so sánh: `saddle`
(chỉ cấu hình nhẹ nhất), `deg` (saddle − ln g, g = số cấu hình nhẹ
nhất), `trunc t` (cộng chính xác cấu hình trọng lượng ≤ w_min + t),
`ball R` (cộng cấu hình trong bán kính Hamming R quanh tập yên ngựa),
`exact` (oracle). Mã thử: Steane [[7,1,3]], toric [[18,2,3]],
cylinder biên mở n=20/21 (phá đối xứng tịnh tiến), bivariate bicycle
cùng họ đơn thức với bài báo nhưng l,m nhỏ: [[24,3,6]] và [[24,6,6]].

## Phát hiện chính (quy mô nhỏ, kiểm chứng được)

- **Entropy chỉ quan trọng khi suy biến bất đối xứng.** Mã đối xứng
  Steane và toric3: saddle = exact gần như tuyệt đối mọi p
  (toric3 chỉ lệch 1,001 ở p=0,05) dù 34% syndrome của toric3 có
  hoà trọng lượng yên ngựa giữa các lớp — hoà nhưng suy biến hai phía
  bằng nhau nên entropy tự triệt tiêu. Ngược lại cylinder biên mở
  4×2 (64,5% syndrome hoà): saddle thua exact **1,115 lần** gần như
  không đổi từ p=0,001 đến 0,05; cyl3×3 thua 1,040–1,061; BB
  [[24,3,6]] thua tăng theo p: 1,012 ở p=0,001 lên 1,107 ở p=0,05.
- **Số hạng suy biến −ln g cứu gần như toàn bộ.** `deg` đưa tỉ lệ
  LER/exact xuống 1,000–1,007 ở mọi mã và mọi p ≤ 0,05;
  `trunc1` (thêm một lớp trọng lượng) chạm 1,000 ở hầu hết cấu hình
  với chi phí rẻ: cylinder p=0,01 chỉ xét trung bình 9,9 cấu hình
  trên lớp 1.024 cấu hình, BB [[24,3,6]] xét 9,6/512. Lưu ý chẵn lẻ:
  ở BB không có cấu hình nào ở trọng lượng w_min+1 (trọng lượng trong
  lớp cố định chẵn lẻ) nên trunc1 = deg và phải nhảy t=2 (55,1 cấu
  hình) mới thêm thông tin.
- **Ball dao động quanh yên ngựa bị chặn bởi trọng lượng stabilizer.**
  Hai cấu hình cùng lớp khác nhau một stabilizer; toric3 stabilizer
  nhẹ nhất trọng lượng 4 nên ball R=1,2,3 đều chỉ chứa đúng tập yên
  ngựa (2,22% cấu hình của lớp, LER = deg). Cylinder R=3 mới chạm
  lớp dao động đầu tiên (0,24% → 1,56% cấu hình, LER/exact
  1,002 → 1,000 ở p=0,01). Cửa sổ năng lượng `trunc t` không gặp rào
  này — nó quét theo trọng lượng chứ không theo khoảng cách Hamming.
- **Flip quyết định nhiều hơn hẳn thiệt hại LER.** Cylinder p=0,01:
  saddle chọn khác exact ở 0,73% xác suất syndrome nhưng LER chỉ
  thừa 11,5% tương đối — flip tập trung ở syndrome hai lớp gần suy
  biến, nơi chọn sai cũng rẻ. Sai số năng lượng tự do trung bình của
  saddle ở p=0,1 là 0,398 (deg 0,189, trunc1 0,049) trong khi
  T_eff = 0,455: ở nhiệt độ đó entropy không còn là hiệu chỉnh nhỏ.
- **Greedy descent: reach cao chưa đủ, proposal quyết định.** Từ
  proposal chỉ-phụ-thuộc-syndrome (nghiệm riêng + coset rep), descent
  bằng move stabilizer chạm đúng yên ngựa 87–95% số lớp ở p=0,01
  nhưng LER vẫn tệ gấp ~25 lần oracle saddle (toric3: 5,0% so
  0,20%) vì 5–10% lớp kẹt trên yên ngựa đúng lúc lớp thật bị kẹt.
  Restart nhiễu 8 lần cứu toric3 về đúng oracle (0,30% ở p=0,01,
  2,05% ở p=0,03) và cylinder một phần (1,23% so oracle 0,55%),
  nhưng **không cứu được BB**: move là hàng H_X trọng lượng 6, quá
  thô, reach từ khởi đầu nhiễu chỉ 0,65 và restart8 LER 4,30% so
  oracle 0,043%. Đây là lý do FEED cần proposal BP tốt thay vì
  descent từ điểm tuỳ ý.
- **Hook fault sụp khoảng cách hiệu dụng nhưng lệch mô hình lại rẻ.**
  Thêm một hook fault mỗi check (ancilla lan sang cặp qubit đầu của
  check) vào cylinder: LER exact nhảy lên 2,37% ngay ở p=0,003
  (≈8p, một hook đơn đã gây lỗi logic không phân biệt được), nhưng
  decoder dùng mô hình chỉ-data (bỏ qua hook) chỉ thua decoder đúng
  mô hình 1,000–1,002 lần; min-fault-weight thua 1,004–1,030,
  deg/trunc1 lại cứu về 1,000. Cái đắt là vật lý hook, không phải
  việc decoder không biết hook.
- **Prior nhiễu: ensemble trung bình F bền, một restart thì thảm.**
  Nhân prior từng qubit với `exp(σ·g)`, g ~ N(0,1): một restart ở
  σ=2 cho LER gấp 4,7–4,9 lần exact dù tính F chính xác dưới prior
  sai; ensemble 16 restart lấy trung bình F giữ tỉ lệ 1,002 ở σ=2
  và 1,000–1,002 ở σ ≤ 1 (tốt hơn bỏ phiếu đa số: 1,011–1,030 ở
  σ=2). Nhiễu prior là thuốc giải hoà suy biến tốt — miễn là gộp
  bằng trung bình năng lượng tự do chứ không bỏ phiếu cứng.

## Chạy

```bash
python3 -m unittest discover -s tests   # 25 test
python3 -m benchmarks.bench             # 8 bảng, ~95 giây
```

Thư viện chuẩn thuần. Benchmark liệt kê 2^24 cấu hình cho hai mã BB
nên chậm; test chỉ dùng mã nhỏ (~16 giây).

## Giới hạn

Chỉ đọc abstract; định nghĩa FEED thật (cách cộng entropy dao động,
move descent, cách gộp restart BP) có thể khác tái dựng này. Mã ở
đây n ≤ 24, khoảng cách ≤ 6, nhiễu i.i.d. hoặc hook đơn giản hoá —
không suy ra được hệ số 1,4–10 lần trên [[144,12,12]]/[[288,12,18]]
dưới nhiễu mức mạch đầy đủ. Descent dùng move stabilizer tường minh
và proposal nghiệm riêng, không phải BP-OSD.

## English summary

Exact small-scale reconstruction of FEED-style free-energy decoding
(arXiv:2612.35012, abstract only). For CSS-like codes with n ≤ 24
(Steane, toric, open-boundary cylinder, tiny bivariate bicycle
[[24,3,6]]/[[24,6,6]]), class free energies and logical error rates
are computed exactly by Gray-code enumeration. Saddle-only decoding
matches the exact decoder on symmetric codes but loses up to 1.115×
when class degeneracy is asymmetric (open boundaries); adding the
degeneracy entropy −ln g recovers almost everything (≤1.007×), and a
one-weight-layer truncation is exact at ~1–2% of the class examined.
Hamming balls around the saddle are blocked by the minimum stabilizer
weight. Greedy descent reaches the saddle 87–95% of the time yet its
LER is ~25× the oracle without good proposals; perturbed restarts fix
the toric code but not BB, whose weight-6 moves are too coarse. Hook
faults collapse the effective distance (≈8p logical rate) while
decoding with a data-only model costs almost nothing. Perturbed-prior
ensembles combined by mean free energy stay within 1.002× of exact
even at σ=2, where a single restart is 4.7–4.9× worse.
