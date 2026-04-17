# Ethereum Fraud Detection System

This application uses Advanced Machine Learning to detect illicit Ethereum accounts based on transaction behavior.

## 🚀 How to Start the Application

To run the project, you need to open **two terminal windows**.

### Terminal 1: Backend (FastAPI)
Run these commands from the main folder (`c:\Ethereum Transactions`):
```bash
pip install -r requirements.txt
python main.py
```
*The backend will be live at http://localhost:8000*

### Terminal 2: Frontend (React)
Run these commands from the `frontend` folder:
```bash
npm run dev
```
*The dashboard will be live at http://localhost:5173*

---

## 📊 How to Use the Dashboard
1. Open **[http://localhost:5173](http://localhost:5173)** in your browser.
2. Click **"Choose File"**.
3. Select **`data/ethereum.csv`** from your project folder.
4. Click **"Start Analysis"**.
5. View the real-time AI performance results, including ROC Curves and Confusion Matrices.

## 🛠️ Project Structure
- `main.py`: The FastAPI server (Entry point).
- `preprocessing.py`: Data loading and cleaning.
- `features.py`: Feature selection logic.
- `train_model.py`: Model training logic.
- `evaluate.py`: Evaluation and visualization logic.
- `predict.py`: Transaction prediction logic.
- `data/`: Contains `ethereum.csv`.
- `frontend/`: React application source code.
- `visualizations/`: Generated plots and charts.
