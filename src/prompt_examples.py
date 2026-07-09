# -*- coding: utf-8 -*-
"""
Hardcoded few-shot examples from training data
"""
from typing import Dict, List, Tuple

# VINLI examples (labels: 0=entailment, 1=contradiction, 2=neutral)
VINLI_EXAMPLES = {
    "0": [  # Entailment
        (
            "Sau dự án điện mặt trời, Tập đoàn Trung Nam vừa bán 35,1% cổ phần Nhà máy Điện gió Trung Nam cho Công ty Hitachi Sustainable Energy.",
            "Công ty Hitachi Sustainable Energy có cổ phần trong Nhà máy Điện gió Trung Nam.",
            "0"
        ),
        (
            "Tập đoàn Trung Nam cho biết, với 64,9% cổ phần còn lại họ vẫn giữ vai trò quyết định trong điều hành, định hướng phát triển của dự án điện gió Trung Nam.",
            "Tập đoàn Trung Nam nắm giữ phần lớn lượng cổ phần của Nhà máy Điện gió.",
            "0"
        ),
        (
            "Tháng trước, Tổ chức Hợp tác và Phát triển Kinh tế (OECD) công bố FDI năm 2020 giảm 38% xuống mức thấp nhất tính từ năm 2005.",
            "Tổ chức Hợp Tác và Phát Triển Kinh Tế còn có tên viết tắt là OECD.",
            "0"
        ),
    ],
    "1": [  # Contradiction
        (
            "Sau dự án điện mặt trời, Tập đoàn Trung Nam vừa bán 35,1% cổ phần Nhà máy Điện gió Trung Nam cho Công ty Hitachi Sustainable Energy.",
            "Tập đoàn Trung Nguyên vừa bán hơn hơn 30% cổ phần cho Tập đoàn Vingroup.",
            "1"
        ),
        (
            "Dự án Nhà máy Điện gió Trung Nam, tổng số vốn đầu tư tương đương 4.000 tỷ đồng, có công suất 151,95 MW.",
            "Sản lượng điện dự kiến tạo ra trong một năm tại Nhà máy Điện gió Trung Nam lên đến hàng chục triệu kWh.",
            "1"
        ),
        (
            "Từ nay tới năm 2028, dòng vốn đầu tư được dự báo không thể trở lại ngưỡng kỷ lục của năm 2016.",
            "Theo như dự đoán thì dòng vốn đầu tư từ nay cho đến năm 2028 sẽ đạt mức kỷ lục trong 20 năm vừa qua.",
            "1"
        ),
    ],
    "2": [  # Neutral
        (
            "Sau dự án điện mặt trời, Tập đoàn Trung Nam vừa bán 35,1% cổ phần Nhà máy Điện gió Trung Nam cho Công ty Hitachi Sustainable Energy.",
            "Tập đoàn Trung Nam có ý định bán toàn bộ cổ phần Nhà máy Điện gió Trung Nam cho Công ty Hitachi Sustainable Energy.",
            "2"
        ),
        (
            "Dự án Nhà máy Điện gió Trung Nam, tổng số vốn đầu tư tương đương 4.000 tỷ đồng, có công suất 151,95 MW.",
            "Dự án Nhà máy Điện gió Trung Nam là dự án có quy mô lớn thứ hai của tập đoàn Trung Nam.",
            "2"
        ),
        (
            "Từ nay tới năm 2028, dòng vốn đầu tư được dự báo không thể trở lại ngưỡng kỷ lục của năm 2016.",
            "Từ sau năm 2028 thì dòng vốn đầu tư có khả năng đạt ngưỡng kỷ lục so với những năm trước.",
            "2"
        ),
    ],
}

# ViMedNLI examples (labels: entailment, contradiction, neutral)
VIMEDNLI_EXAMPLES = {
    "entailment": [
        (
            "các thử nghiệm đáng chú ý với cr giá tiền baseline giá tiền trên mỗi hồ sơ cũ vầ lactate giá tiền",
            "bệnh nhân có nồng độ cr giá tiền mol l tăng cr",
            "entailment"
        ),
        (
            "rung giật nhãn cầu và xoắn cánh tay phải đã được ghi nhận",
            "bệnh nhân có xét nghiệm thần kinh bất thường",
            "entailment"
        ),
        (
            "bệnh nhân đã được bác sĩ của mình thăm khám sau khi anh phàn nàn về tiền sử khó thở trong một tuần khi gắng sức và căng cứng hàm",
            "bệnh nhân có triệu chứng của đợt suy tim sung huyết kịch phát",
            "entailment"
        ),
    ],
    "contradiction": [
        (
            "các thử nghiệm đáng chú ý với cr giá tiền baseline giá tiền trên mỗi hồ sơ cũ vầ lactate giá tiền",
            "bệnh nhân có cr bình thường",
            "contradiction"
        ),
        (
            "rung giật nhãn cầu và xoắn cánh tay phải đã được ghi nhận",
            "bệnh nhân có kết quả kiểm tra thần kinh bình thường",
            "contradiction"
        ),
        (
            "bệnh nhân đã được bác sĩ của mình thăm khám sau khi anh phàn nàn về tiền sử khó thở trong một tuần khi gắng sức và căng cứng hàm",
            "bệnh nhân không có triệu chứng gì",
            "contradiction"
        ),
    ],
    "neutral": [
        (
            "các thử nghiệm đáng chú ý với cr giá tiền baseline giá tiền trên mỗi hồ sơ cũ vầ lactate giá tiền",
            "bệnh nhân có lượng nitơ urê máu bun cao",
            "neutral"
        ),
        (
            "rung giật nhãn cầu và xoắn cánh tay phải đã được ghi nhận",
            "bệnh nhân bị đột quỵ cấp tính",
            "neutral"
        ),
        (
            "bệnh nhân đã được bác sĩ của mình thăm khám sau khi anh phàn nàn về tiền sử khó thở trong một tuần khi gắng sức và căng cứng hàm",
            "bệnh nhân bị bệnh động mạch vành",
            "neutral"
        ),
    ],
}


def get_fewshot_examples(task: str = 'vinli', num_shots: int = 3) -> Dict[str, List[Tuple[str, str, str]]]:
    """
    Get few-shot examples for a task.
    
    Args:
        task: 'vinli' or 'vimednli'
        num_shots: Number of examples per class
        
    Returns:
        Dict[label -> List[(premise, hypothesis, label)]]
    """
    if task.lower() == 'vinli':
        all_examples = VINLI_EXAMPLES
    elif task.lower() == 'vimednli':
        all_examples = VIMEDNLI_EXAMPLES
    else:
        raise ValueError(f"Unknown task: {task}")
    
    # Return num_shots per class
    result = {}
    for label, examples in all_examples.items():
        result[label] = examples[:num_shots]
    
    return result
