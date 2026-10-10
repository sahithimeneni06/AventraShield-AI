import axios from 'axios';

export const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:5000/api';

export const apiClient = axios.create({
  baseURL: API_URL,
  headers: {
    'Content-Type': 'application/json'
  }
});

// Generic error handler
apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    if (!error.response) {
      console.error('API Connection Error:', error.message)
      return Promise.reject({
        code: 'NETWORK_ERROR',
        message: 'Backend is unreachable or connection was reset.',
        originalError: error.message
      })
    }
    
    console.error(`API Error HTTP ${error.response.status}:`, error.response.data || error.message);
    return Promise.reject(error.response?.data?.error || {
      code: `HTTP_${error.response.status}`,
      message: error.message
    });
  }
);
