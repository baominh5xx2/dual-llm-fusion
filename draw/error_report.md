# 1. OVERALL METRICS
- Total samples: 1000
- Accuracy: 55.20%

- Total errors: 448

# 2. CONFUSION MATRIX
```
                    Pred entailment  Pred neutral  Pred contradiction
True entailment                 181           107                  46
True neutral                     60           197                  76
True contradiction               58           101                 174
```

# 3. CLASSIFICATION REPORT
```
               precision    recall  f1-score   support

   entailment       0.61      0.54      0.57       334
      neutral       0.49      0.59      0.53       333
contradiction       0.59      0.52      0.55       333

     accuracy                           0.55      1000
    macro avg       0.56      0.55      0.55      1000
 weighted avg       0.56      0.55      0.55      1000

```

# 4. MOST COMMON CONFUSIONS
```
true_label_name pred_label_name  count
     entailment         neutral    107
  contradiction         neutral    101
        neutral   contradiction     76
        neutral      entailment     60
  contradiction      entailment     58
     entailment   contradiction     46
```

# 5. EXAMPLES OF MOST COMMON ERRORS
### --- TRUE: ENTAILMENT | PRED: NEUTRAL (Count: 107) ---
**P**: VN-Index tăng gần 10 điểm, lên sát 1.230 điểm trong bối cảnh dòng tiền đổ vào chứng khoán tiếp tục suy yếu.
**H**: Vào phiên liền trước, số điểm của VN - Index ở mức xấp xỉ 1220 điểm.
- UID: uit_Adver_1146_1_11_06

**P**: Trong bối cảnh xung đột Israel - Palestine leo thang, siêu mẫu Mỹ Bella Hadid, 24 tuổi, con gái của nhà phát triển bất động sản Palestine Mohamed Hadid, đã tham gia biểu tình trên đường phố New York phản đối các cuộc không kích của Israel vào Dải Gaza.
**H**: Một người mẫu trẻ tuổi có cha là doanh nhân đã xuống đường tại Mỹ để bày tỏ lập trường chống lại hành động quân sự ở Trung Đông.
- UID: uit_Adver_1621_2_11_09

**P**: Bé gái 6 tuổi ở Sóc Trăng ngã đập mặt vào cầu khỉ hơn một tháng trước, khối sưng lớn vùng má phải gây biến dạng mặt, khó há miệng.
**H**: Bé gái 6 tuổi ngã đập mặt vào con khỉ trên cầu ở Sóc Trăng.
- UID: uit_Adver_1484_1_21_08

**P**: Theo đó, khu phức hợp có quy mô hơn 445 ha, tổng vốn đầu tư dự kiến hơn 46.500 tỷ đồng.
**H**: Chi phí xây dựng khu phức hợp dự kiến hơn 46.500 tỷ đồng từ ngân sách vốn đầu tư nước ngoài.
- UID: uit_Adver_1028_3_31_06

**P**: Thu nhập của lãnh đạo quản lý VNPT tăng mạnh so với những năm trước đó có thể do 2020 là năm đầu tiên doanh nghiệp này thực hiện theo Nghị định 20 về thí điểm quản lý lao động, tiền lương, thưởng với một số tập đoàn kinh tế, tổng công ty nhà nước.
**H**: Thu nhập nhân viên VNPT năm 2020 tăng mạnh so với những năm trước.
- UID: uit_Adver_1019_4_31_06

### --- TRUE: CONTRADICTION | PRED: NEUTRAL (Count: 101) ---
**P**: Theo điều tra, đêm 14 rạng sáng 15/5, Quân, Hiếu, Hải cùng ba người bạn sau khi ăn nhậu ở quán thì về nhà Lê Hoàng Tiến (40 tuổi, ở khu đô thị Hoàng Huy, quận Lê Chân) chơi.
**H**: Lê Hoàng Tiến đã nhậu cùng Quân, Hiếu, Hải đêm 14 rạng sáng 15/5.
- UID: uit_Adver_1216_4_31_07

**P**: Sau khi đưa bản thảo di chúc cho nhân viên Ngân hàng Di chúc, Lily được đánh giá tâm thần, quay video... trong suốt ba giờ đồng hồ tiếp theo bởi nội dung di chúc liên quan đến ngôi nhà và khoản tiết kiệm hàng chục nghìn tệ - toàn bộ thu nhập của Lily từ khi đi làm.
**H**: Lily đi làm ba giờ đồng hồ một ngày.
- UID: uit_Adver_2524_2_31_13

**P**: Đạo diễn Trương Nghệ Mưu nói tiêu chuẩn cơ bản của ông khi tìm diễn viên là không phẫu thuật thẩm mỹ.
**H**: Trương Nghệ Mưu là người kì thị phẫu thuật thẩm mỹ.
- UID: uit_Adver_650_1_31_04

**P**: Trước sự đi xuống của giá vàng quốc tế, các đơn vị kinh doanh vàng miếng trong nước cũng giảm 50.000-100.000 đồng một lượng ngay lúc mở cửa, nhưng khoảng nửa tiếng sau đã điều chỉnh trở lại bằng mức của chiều hôm qua.
**H**: Trước khi giá vàng quốc tế đi xuống, các đơn vị kinh doanh vàng trong nước đồng loạt giảm 50.000-100.000 đồng một lượng ngay lúc mở cửa.
- UID: uit_Adver_1152_5_21_06

**P**: Man Utd đã thắng 20 trận mùa này, tức một nửa trong số đó là những màn ngược dòng.
**H**: Man Utd đã có đến tận 10 trận bị dẫn trước nhưng vẫn chiến thắng trong mùa này.
- UID: uit_Adver_1923_3_11_10

### --- TRUE: NEUTRAL | PRED: CONTRADICTION (Count: 76) ---
**P**: Huawei cho rằng các lệnh trừng phạt của Mỹ với hãng là một phần nguyên nhân dẫn đến tình trạng thiếu chip toàn cầu.
**H**: Huawei đang trong tình trạng khó khăn trầm trọng về chuỗi cung ứng.
- UID: uit_Adver_86_1_11_01

**P**: Khu phức hợp nghỉ dưỡng giải trí cao cấp Vân Đồn (Quảng Ninh) có kinh doanh casino và thí điểm cho người Việt vào chơi lần thứ hai được trình Thủ tướng.
**H**: Khu phức hợp nghỉ dưỡng giải trí cao cấp Vân Đồn (Quảng Ninh) sẽ chỉ cho người Việt vào chơi casino.
- UID: uit_Adver_1028_1_31_06

**P**: Hầu hết taxi bay đều có cánh quạt gắn bên ngoài để tạo lực đẩy.
**H**: Lực đẩy của tất cả taxi bay được tạo ra từ cánh quạt gắn bên ngoài.
- UID: uit_Adver_923_2_21_05

**P**: Đêm qua 17/5, Giám đốc Sở Y tế Hải Phòng Trần Anh Cường cho biết, sáng cùng ngày, nữ giáo viên đến khám tại Bệnh viện Đa khoa Quốc tế Hải Phòng, sau nhiều ngày điều trị ho, sốt không khỏi; kết quả xét nghiệm mẫu bệnh phẩm của cô giáo bằng phương pháp PCR ghi nhận dương tính với nCoV (hiện Bộ Y tế chưa công bố, nên là ca nghi nhiễm).
**H**: Nữ giáo viên này có thể đã tiếp xúc với F0 trong thời gian gần đây, dẫn đến lây nhiễm nCoV.
- UID: uit_Adver_2150_2_31_11

**P**: Hôm nay, Ấn Độ ghi nhận thêm hơn 323.000 ca nhiễm mới, nâng tổng số ca nhiễm tại nước này lên hơn 17,6 triệu người.
**H**: Hàng triệu người được ghi nhận nhiễm bệnh tại Ấn Độ hôm nay.
- UID: uit_Adver_1164_2_21_06

### --- TRUE: NEUTRAL | PRED: ENTAILMENT (Count: 60) ---
**P**: Hiện bà được điều trị ở Bệnh viện Thống Nhất (quận Tân Bình), con gái và con dâu thay phiên chăm sóc.
**H**: Người nhà đã đưa bà đến bệnh viện Thống Nhất ở quận Tân Bình để chữa trị khi nhận thấy sức khỏe của người mẹ không ổn.
- UID: uit_Adver_723_3_11_04

**P**: Tai nạn xảy ra giữa chương trình thử nghiệm và nghiên cứu kéo dài một tháng, dấy lên tranh cãi về những kế hoạch khai thác khoáng sản ở đáy biển.
**H**: Một sự kiện không mong muốn đã gián đoạn hoạt động thăm dò tài nguyên biển sâu suốt 30 ngày, làm bùng phát tranh luận về tính khả thi của dự án.
- UID: uit_Adver_926_2_11_05

**P**: "Góc nhìn từ tàu USS Thunderbolt khi xuồng vũ trang và trực thăng Hải quân Vệ binh Cách mạng Hồi giáo Iran (IRGCN) cơ động gây mất an toàn ở gần lực lượng Mỹ đang di chuyển qua eo biển Hormuz hôm 10/5, cũng như góc nhìn từ tàu USS Squall khi hai xuồng tiếp cận tàu tuần tra US CGC Maui.
**H**: Lực lượng Iran đã thực hiện các hành động khiến tình hình trở nên nguy hiểm cho hạm đội Mỹ tại eo biển Hormuz.
- UID: uit_Adver_1712_2_11_09

**P**: Người phát ngôn Lầu Năm Góc John Kirby cho biết có thời điểm xuồng Iran chỉ cách tàu tuần duyên Mỹ khoảng 140 m, uy hiếp an toàn cho thủy thủ đoàn hai bên.
**H**: Người phát ngôn của Bộ Quốc phòng Hoa Kỳ John Kirby nói Iran đang đe doạ sự an toàn của thuỷ thủ Mỹ.
- UID: uit_Adver_1712_4_11_09

**P**: Kết quả truy vết của công an Hải Dương xác định "bệnh nhân 3051" khai báo quanh co khi lực lượng chức năng khai thác thông tin điều tra dịch tễ.
**H**: Xác định được "bệnh nhân 3051" dương tính khi đang điều tra vụ án vượt biên trái phép.
- UID: uit_Adver_1233_5_31_07

