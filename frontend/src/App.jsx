import React, { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import { Line } from 'react-chartjs-2';
import { Chart as ChartJS, registerables } from 'chart.js';
import { MessageSquare, BarChart2, Send, Paperclip, Bot, User, Activity, Grid } from 'lucide-react';

ChartJS.register(...registerables);

export default function App() {
  // 1. QUẢN LÝ TRẠNG THÁI TAB VÀ CHAT
  const [activeTab, setActiveTab] = useState('chat');
  const [messages, setMessages] = useState([
    { id: 1, sender: 'bot', text: 'Xin chào bác sĩ! Tôi là hệ thống AI Định Tuyến Động Sâu. Hãy nhập các chỉ số sức khỏe, đính kèm ảnh X-quang phổi hoặc paste chuỗi dữ liệu EEG để tôi tự động phân phối luồng xử lý nhé.' }
  ]);
  const [inputText, setInputText] = useState('');
  const [selectedFile, setSelectedFile] = useState(null);
  const [loading, setLoading] = useState(false);
  
  // 2. QUẢN LÝ DỮ LIỆU ĐỒ THỊ TRAINING
  const [selectedLogModel, setSelectedLogModel] = useState('ann');
  const [chartData, setChartData] = useState(null);

  // 3. QUẢN LÝ DỮ LIỆU MA TRẬN NHẦM LẪN
  const [selectedMatrixModel, setSelectedMatrixModel] = useState('ann');
  const [matrixData, setMatrixData] = useState(null);

  const messagesEndRef = useRef(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  // HÀM FETCH LOG TRAINING
  const fetchChartLogs = async (model) => {
    try {
      const response = await axios.get(`http://127.0.0.1:8000/api/logs/${model}`);
      if (response && response.data && response.data.status === 'success' && response.data.epochs) {
        const data = response.data;
        setChartData({
          labels: data.epochs.map(e => `Epoch ${e}`),
          datasets: [
            { label: 'Train Loss', data: data.train_loss || [], borderColor: '#ef4444', backgroundColor: 'rgba(239, 68, 68, 0.1)', tension: 0.1 },
            { label: 'Val Loss', data: data.val_loss || [], borderColor: '#f97316', backgroundColor: 'rgba(249, 115, 22, 0.1)', tension: 0.1 },
            { label: 'Train Accuracy', data: data.train_acc || [], borderColor: '#3b82f6', backgroundColor: 'rgba(59, 130, 246, 0.1)', tension: 0.1 },
            { label: 'Val Accuracy', data: data.val_acc || [], borderColor: '#10b981', backgroundColor: 'rgba(16, 185, 129, 0.1)', tension: 0.1 }
          ]
        });
      } else {
        setChartData(null);
      }
    } catch (error) {
      console.error("Lỗi lấy log file Excel:", error);
      setChartData(null);
    }
  };

  // HÀM FETCH MA TRẬN NHẦM LẪN (TỪ JSON)
  const fetchMatrixData = async (model) => {
    try {
      const response = await axios.get(`http://127.0.0.1:8000/api/matrix/${model}`);
      if (response && response.data && response.data.status === 'success') {
        setMatrixData(response.data.data);
      } else {
        setMatrixData(null);
      }
    } catch (error) {
      console.error("Lỗi lấy file JSON Ma trận:", error);
      setMatrixData(null);
    }
  };

  // LẮNG NGHE SỰ KIỆN CHUYỂN TAB ĐỂ FETCH ĐÚNG DỮ LIỆU
  useEffect(() => {
    if (activeTab === 'dashboard') {
      fetchChartLogs(selectedLogModel);
    } else if (activeTab === 'matrix') {
      fetchMatrixData(selectedMatrixModel);
    }
  }, [activeTab, selectedLogModel, selectedMatrixModel]);

  // XỬ LÝ GỬI TIN NHẮN
  const handleSendMessage = async (e) => {
    e.preventDefault();
    if (!inputText.trim() && !selectedFile) return;

    const displayExt = inputText.trim() ? inputText : "Đang gửi tập tin phân tích hình ảnh chuyên khoa...";
    const userMsg = {
      id: Date.now(),
      sender: 'user',
      text: displayExt,
      fileName: selectedFile ? selectedFile.name : null
    };

    setMessages(prev => [...prev, userMsg]);
    
    const textToSend = inputText;
    setInputText('');
    setLoading(true);

    const formData = new FormData();
    formData.append('message', textToSend);
    if (selectedFile) {
      formData.append('file', selectedFile);
    }

    try {
      const response = await axios.post('http://127.0.0.1:8000/api/chat', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      
      setMessages(prev => [...prev, {
        id: Date.now() + 1,
        sender: 'bot',
        text: response.data.reply || "Không có phản hồi từ mô hình.",
        decision: response.data.routing_decision || []
      }]);
    } catch (error) {
      setMessages(prev => [...prev, {
        id: Date.now() + 1,
        sender: 'bot',
        text: '❌ Không thể kết nối với server Backend AI. Vui lòng kiểm tra xem file main.py đã chạy chưa!'
      }]);
    } finally {
      setLoading(false);
      setSelectedFile(null);
    }
  };

  return (
    <div style={{ fontFamily: 'Segoe UI, sans-serif', backgroundColor: '#f0f2f5', minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
      {/* HEADER & THANH ĐIỀU HƯỚNG TAB */}
      <header style={{ backgroundColor: '#1e3a8a', color: 'white', padding: '15px 20px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', boxShadow: '0 2px 4px rgba(0,0,0,0.1)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <Activity size={28} color="#10b981" />
          <h1 style={{ margin: 0, fontSize: '20px', fontWeight: '600' }}>HUIT Smart Medical AI</h1>
        </div>
        <div style={{ display: 'flex', gap: '10px' }}>
          <button onClick={() => setActiveTab('chat')} style={{ backgroundColor: activeTab === 'chat' ? '#3b82f6' : 'transparent', color: 'white', border: '1px solid white', padding: '8px 16px', borderRadius: '6px', cursor: 'pointer', display: 'flex', alignItems: 'center', gap: '6px', fontWeight: '500' }}>
            <MessageSquare size={18} /> Trợ Lý Chatbot
          </button>
          <button onClick={() => setActiveTab('dashboard')} style={{ backgroundColor: activeTab === 'dashboard' ? '#3b82f6' : 'transparent', color: 'white', border: '1px solid white', padding: '8px 16px', borderRadius: '6px', cursor: 'pointer', display: 'flex', alignItems: 'center', gap: '6px', fontWeight: '500' }}>
            <BarChart2 size={18} /> Đồ Thị Training Log
          </button>
          <button onClick={() => setActiveTab('matrix')} style={{ backgroundColor: activeTab === 'matrix' ? '#3b82f6' : 'transparent', color: 'white', border: '1px solid white', padding: '8px 16px', borderRadius: '6px', cursor: 'pointer', display: 'flex', alignItems: 'center', gap: '6px', fontWeight: '500' }}>
            <Grid size={18} /> Ma Trận Nhầm Lẫn
          </button>
        </div>
      </header>

      <main style={{ flex: 1, maxWidth: '1200px', width: '100%', margin: '20px auto', backgroundColor: 'white', borderRadius: '12px', boxShadow: '0 4px 6px rgba(0,0,0,0.05)', display: 'flex', overflow: 'hidden', minHeight: '75vh' }}>
        
        {/* ========================================================== */}
        {/* TAB 1: CHATBOT Y TẾ */}
        {/* ========================================================== */}
        {activeTab === 'chat' && (
          <div style={{ display: 'flex', flexDirection: 'column', flex: 1, height: '75vh' }}>
            <div style={{ flex: 1, padding: '20px', overflowY: 'auto', backgroundColor: '#f8fafc', display: 'flex', flexDirection: 'column', gap: '15px' }}>
              {messages.map((msg) => (
                <div key={msg.id} style={{ display: 'flex', justifyContent: msg.sender === 'user' ? 'flex-end' : 'flex-start', alignItems: 'flex-start', gap: '10px' }}>
                  {msg.sender === 'bot' && <div style={{ backgroundColor: '#1e3a8a', padding: '8px', borderRadius: '50%', color: 'white', display: 'flex' }}><Bot size={20} /></div>}
                  
                  {/* ĐÃ SỬA LỖI TẠI ĐÂY: Thêm wordBreak và overflowWrap để chống tràn khung */}
                  <div style={{ 
                    backgroundColor: msg.sender === 'user' ? '#3b82f6' : 'white', 
                    color: msg.sender === 'user' ? 'white' : '#1e293b', 
                    padding: '12px 16px', 
                    borderRadius: '12px', 
                    maxWidth: '70%', 
                    boxShadow: '0 1px 3px rgba(0,0,0,0.1)', 
                    whiteSpace: 'pre-wrap', 
                    wordBreak: 'break-word', 
                    overflowWrap: 'break-word' 
                  }}>
                    {msg.text}
                    {msg.fileName && <div style={{ fontSize: '12px', marginTop: '5px', opacity: 0.8, fontStyle: 'italic' }}>📎 File đính kèm: {msg.fileName}</div>}
                    {msg.decision && msg.decision.length > 0 && (
                      <div style={{ marginTop: '8px', display: 'flex', gap: '5px', flexWrap: 'wrap' }}>
                        {msg.decision.map(net => (
                          <span key={net} style={{ backgroundColor: '#10b981', color: 'white', fontSize: '11px', padding: '2px 8px', borderRadius: '12px', fontWeight: 'bold' }}>⚡ Cổng {net} mở</span>
                        ))}
                      </div>
                    )}
                  </div>
                  {msg.sender === 'user' && <div style={{ backgroundColor: '#64748b', padding: '8px', borderRadius: '50%', color: 'white', display: 'flex' }}><User size={20} /></div>}
                </div>
              ))}
              {loading && <div style={{ fontStyle: 'italic', color: '#64748b', fontSize: '14px', paddingLeft: '40px' }}>🤖 Trợ lý AI đang điều phối cổng định tuyến và phân tích dữ liệu...</div>}
              <div ref={messagesEndRef} />
            </div>

            <form onSubmit={handleSendMessage} style={{ borderTop: '1px solid #e2e8f0', padding: '15px', display: 'flex', gap: '10px', alignItems: 'center', backgroundColor: 'white' }}>
              <label style={{ cursor: 'pointer', color: '#64748b', padding: '8px', borderRadius: '50%', backgroundColor: '#f1f5f9', display: 'flex' }} title="Đính kèm file ảnh X-Quang">
                <Paperclip size={20} />
                <input type="file" onChange={(e) => setSelectedFile(e.target.files[0])} style={{ display: 'none' }} />
              </label>
              {selectedFile && <span style={{ fontSize: '13px', backgroundColor: '#e0f2fe', color: '#0369a1', padding: '4px 8px', borderRadius: '4px', maxWidth: '150px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{selectedFile.name}</span>}
              <input type="text" value={inputText} onChange={(e) => setInputText(e.target.value)} placeholder="Nhập tin nhắn lâm sàng hoặc dán chuỗi sóng não EEG..." style={{ flex: 1, padding: '12px', borderRadius: '8px', border: '1px solid #cbd5e1', outline: 'none' }} />
              <button type="submit" disabled={loading} style={{ backgroundColor: '#1e3a8a', color: 'white', padding: '12px 20px', borderRadius: '8px', border: 'none', cursor: 'pointer', display: 'flex', alignItems: 'center', gap: '5px', fontWeight: '500' }}>
                Gửi <Send size={16} />
              </button>
            </form>
          </div>
        )}

        {/* ========================================================== */}
        {/* TAB 2: BIỂU ĐỒ TRAINING LOG */}
        {/* ========================================================== */}
        {activeTab === 'dashboard' && (
          <div style={{ flex: 1, padding: '30px', display: 'flex', flexDirection: 'column', gap: '20px', height: '75vh', overflowY: 'auto' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderBottom: '2px solid #e2e8f0', paddingBottom: '15px' }}>
              <h2 style={{ margin: 0, fontSize: '18px', color: '#1e3a8a', fontWeight: '600' }}>Biểu đồ kiểm định thông số học tập (Excel Log)</h2>
              <select value={selectedLogModel} onChange={(e) => setSelectedLogModel(e.target.value)} style={{ padding: '8px 12px', borderRadius: '6px', border: '1px solid #cbd5e1', outline: 'none', cursor: 'pointer', fontWeight: '600', color: '#1e3a8a' }}>
                <option value="ann">Mạng ANN (Dữ liệu bảng)</option>
                <option value="cnn">Mạng CNN (DenseNet121 Ảnh)</option>
                <option value="lstm">Mạng LSTM (Tín hiệu EEG)</option>
              </select>
            </div>
            
            <div style={{ flex: 1, position: 'relative', minHeight: '400px', width: '100%', display: 'flex', justifyContent: 'center', alignItems: 'center' }}>
              {chartData ? (
                <Line data={chartData} options={{ responsive: true, maintainAspectRatio: false }} />
              ) : (
                <div style={{ color: '#64748b', fontStyle: 'italic', textAlign: 'center' }}>
                  📊 Đang tải hoặc chưa tìm thấy dữ liệu Excel của mạng này.<br/>
                  <span style={{ fontSize: '12px', color: '#94a3b8' }}>Hãy đảm bảo bạn đã chạy xong tiến trình huấn luyện tương ứng.</span>
                </div>
              )}
            </div>
          </div>
        )}

        {/* ========================================================== */}
        {/* TAB 3: MA TRẬN NHẦM LẪN (CONFUSION MATRIX) */}
        {/* ========================================================== */}
        {activeTab === 'matrix' && (
          <div style={{ flex: 1, padding: '30px', display: 'flex', flexDirection: 'column', gap: '20px', height: '75vh', overflowY: 'auto', backgroundColor: '#f8fafc' }}>
            
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderBottom: '2px solid #e2e8f0', paddingBottom: '15px' }}>
              <div>
                <h2 style={{ margin: 0, fontSize: '18px', color: '#1e3a8a', fontWeight: '600' }}>Đánh giá độ chính xác chẩn đoán trên tập Test</h2>
                <p style={{ margin: '5px 0 0 0', fontSize: '13px', color: '#64748b' }}>Phân tích các ca AI chẩn đoán đúng và các ca AI bị nhầm lẫn</p>
              </div>
              <select value={selectedMatrixModel} onChange={(e) => setSelectedMatrixModel(e.target.value)} style={{ padding: '8px 12px', borderRadius: '6px', border: '1px solid #cbd5e1', outline: 'none', cursor: 'pointer', fontWeight: '600', color: '#1e3a8a', backgroundColor: 'white' }}>
                <option value="ann">Mạng ANN (Dữ liệu bảng)</option>
                <option value="cnn">Mạng CNN (DenseNet121 Ảnh)</option>
                <option value="lstm">Mạng LSTM (Tín hiệu EEG)</option>
              </select>
            </div>
            
            <div style={{ flex: 1, display: 'flex', justifyContent: 'center', alignItems: 'center', overflowX: 'auto', padding: '10px' }}>
              {matrixData ? (
                <div style={{ backgroundColor: 'white', padding: '20px', borderRadius: '12px', boxShadow: '0 4px 15px rgba(0,0,0,0.05)' }}>
                  <table style={{ borderCollapse: 'collapse', textAlign: 'center', minWidth: '600px' }}>
                    
                    <thead>
                      <tr>
                        <th rowSpan={2} colSpan={2} style={{ border: 'none' }}></th>
                        <th colSpan={matrixData.labels.length} style={{ padding: '12px', backgroundColor: '#1e3a8a', color: 'white', borderRadius: '8px 8px 0 0', fontSize: '16px', letterSpacing: '1px' }}>
                          💻 AI DỰ ĐOÁN LÀ
                        </th>
                      </tr>
                      <tr>
                        {matrixData.labels.map(l => (
                          <th key={l} style={{ padding: '12px 15px', backgroundColor: '#e0f2fe', color: '#0369a1', borderBottom: '2px solid #bae6fd', fontSize: '14px', maxWidth: '120px', wordWrap: 'break-word' }}>
                            {l}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    
                    <tbody>
                      {matrixData.matrix.map((row, i) => {
                        const maxVal = Math.max(...row);
                        
                        return (
                          <tr key={i}>
                            {i === 0 && (
                              <th rowSpan={matrixData.labels.length} style={{ width: '40px', padding: '10px', backgroundColor: '#10b981', color: 'white', borderRadius: '8px 0 0 8px', fontSize: '16px', letterSpacing: '1px', writingMode: 'vertical-rl', transform: 'rotate(180deg)' }}>
                                🩺 BỆNH THỰC TẾ
                              </th>
                            )}
                            
                            <th style={{ padding: '12px 15px', backgroundColor: '#ecfdf5', color: '#047857', borderRight: '2px solid #a7f3d0', borderBottom: '1px solid #e2e8f0', fontSize: '14px', maxWidth: '120px', wordWrap: 'break-word' }}>
                              {matrixData.labels[i]}
                            </th>
                            
                            {row.map((val, j) => {
                              const isCorrect = (i === j);
                              const intensity = maxVal > 0 ? (val / maxVal) : 0;
                              
                              const bgColor = isCorrect 
                                  ? `rgba(16, 185, 129, ${intensity * 0.8 + 0.1})` 
                                  : `rgba(239, 68, 68, ${intensity * 0.9 + 0.05})`; 
                              
                              return (
                                <td key={j} style={{ 
                                  padding: '18px 15px', 
                                  border: '1px solid #e2e8f0', 
                                  backgroundColor: bgColor, 
                                  fontWeight: val > 0 ? 'bold' : 'normal',
                                  color: (intensity > 0.5) ? 'white' : '#1e293b',
                                  fontSize: '18px',
                                  transition: 'all 0.2s ease-in-out'
                                }}>
                                  {val}
                                </td>
                              );
                            })}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div style={{ color: '#64748b', fontStyle: 'italic', textAlign: 'center', backgroundColor: 'white', padding: '40px', borderRadius: '12px' }}>
                  <div style={{ fontSize: '40px', marginBottom: '15px' }}>🧩</div>
                  Đang tải hoặc chưa tìm thấy dữ liệu Ma trận nhầm lẫn.<br/>
                  <span style={{ fontSize: '13px', color: '#ef4444', fontWeight: 'bold' }}>LƯU Ý: Phải chạy lệnh `py evaluate.py` một lần để AI tạo file kết quả!</span>
                </div>
              )}
            </div>
          </div>
        )}

      </main>
    </div>
  );
}