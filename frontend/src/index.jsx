import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App'; // Gọi trực tiếp App.jsx cùng cấp

const root = ReactDOM.createRoot(document.getElementById('root'));
root.render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);