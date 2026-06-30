import torch
import torch.nn as nn
import torchvision.models as models

# ==========================================
# 1. MẠNG ANN (Giữ lại Batch Normalization - Rất hiệu quả!)
# ==========================================
class TabularANN(nn.Module):
    def __init__(self, input_size=13, num_classes=2):
        super(TabularANN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.BatchNorm1d(64), 
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.network(x)

# ==========================================
# 2. MẠNG CNN (DenseNet121 - Cực kỳ ổn định)
# ==========================================
class ImageCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(ImageCNN, self).__init__()
        self.densenet = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        
        original_first_conv = self.densenet.features.conv0
        self.densenet.features.conv0 = nn.Conv2d(
            1, original_first_conv.out_channels, 
            kernel_size=original_first_conv.kernel_size, 
            stride=original_first_conv.stride, 
            padding=original_first_conv.padding, 
            bias=False
        )
        
        num_ftrs = self.densenet.classifier.in_features
        self.densenet.classifier = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        return self.densenet(x)

# ==========================================
# 3. MẠNG LSTM (QUAY VỀ BẢN CHUẨN 1 CHIỀU)
# ==========================================
# Định nghĩa lớp TimeSeriesLSTM kế thừa từ nn.Module (lớp cơ sở của mọi mô hình PyTorch)
class TimeSeriesLSTM(nn.Module):

    # Hàm khởi tạo mô hình
    # input_size = số đặc trưng đầu vào tại mỗi thời điểm
    # hidden_size = số neuron trong tầng ẩn của LSTM
    # num_layers = số lớp LSTM chồng lên nhau
    # num_classes = số lớp cần dự đoán ở đầu ra
    def __init__(self, input_size=1, hidden_size=128, num_layers=3, num_classes=5):

        # Gọi hàm khởi tạo của lớp cha nn.Module
        super(TimeSeriesLSTM, self).__init__()

        # Khởi tạo mạng LSTM
        self.lstm = nn.LSTM(

            # Số đặc trưng đầu vào mỗi timestep
            input_size,

            # Kích thước vector trạng thái ẩn (hidden state)
            hidden_size,

            # Số tầng LSTM xếp chồng
            num_layers,

            # Dữ liệu đầu vào có dạng:
            # (batch_size, sequence_length, features)
            batch_first=True,

            # Dropout giữa các lớp LSTM
            # Chỉ hoạt động khi num_layers > 1
            dropout=0.2
        )

        # Khối Fully Connected dùng để phân loại kết quả cuối cùng
        self.fc = nn.Sequential(

            # Tầng tuyến tính:
            # hidden_size -> 64 neuron
            nn.Linear(hidden_size, 64),

            # Hàm kích hoạt ReLU
            # Loại bỏ giá trị âm và tăng khả năng học phi tuyến
            nn.ReLU(),

            # Dropout 30% neuron để giảm overfitting
            nn.Dropout(0.3),

            # Tầng đầu ra:
            # 64 neuron -> num_classes lớp dự đoán
            nn.Linear(64, num_classes)
        )

    # Hàm lan truyền thuận (Forward Propagation)
    def forward(self, x):

        # Đưa dữ liệu qua LSTM
        #
        # lstm_out có kích thước:
        # (batch_size, sequence_length, hidden_size)
        #
        # _ chứa (hidden_state, cell_state)
        # nhưng ở đây không sử dụng nên đặt là _
        lstm_out, _ = self.lstm(x)

        # Lấy output của timestep cuối cùng
        #
        # lstm_out[:, -1, :]
        # :
        #   lấy toàn bộ batch
        #
        # -1
        #   lấy thời điểm cuối cùng trong chuỗi
        #
        # :
        #   lấy toàn bộ hidden_size
        #
        # Kết quả có kích thước:
        # (batch_size, hidden_size)
        last_time_step = lstm_out[:, -1, :]

        # Đưa qua các tầng Fully Connected
        out = self.fc(last_time_step)

        # Trả về kết quả phân loại
        return out
# ==========================================
# 4. MẠNG ĐỊNH TUYẾN ĐỘNG SÂU (Deep Dynamic Router)
# ==========================================
class DeepDynamicRouter(nn.Module):
    def __init__(self):
        super(DeepDynamicRouter, self).__init__()
        self.ann = TabularANN()
        self.cnn = ImageCNN()
        self.lstm = TimeSeriesLSTM()

    def forward(self, tabular_data=None, image_data=None, ecg_data=None):
        results = {}
        
        if tabular_data is not None:
            ann_out = self.ann(tabular_data)
            results['tabular_prediction'] = torch.softmax(ann_out, dim=1)
            
        if image_data is not None:
            cnn_out = self.cnn(image_data)
            results['image_prediction'] = torch.softmax(cnn_out, dim=1)
            
        if ecg_data is not None:
            lstm_out = self.lstm(ecg_data)
            results['ecg_prediction'] = torch.softmax(lstm_out, dim=1)
            
        return results