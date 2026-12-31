# AI-Based Smart Inventory Management System

An AI-powered retail inventory management system that combines Computer Vision, Machine Learning, and inventory planning to support shelf monitoring, sales forecasting, and stock replenishment decisions.

---

## 1. Project Overview

The **AI-Based Smart Inventory Management System** is designed to help retailers monitor shelf conditions, detect visible products, analyze historical sales, forecast future demand, and generate inventory reorder recommendations.

The application is developed using Python and Streamlit. It uses a trained YOLOv8 model for shelf object detection, a Random Forest model for sales forecasting, and inventory planning logic for reorder calculations.

## 2. Problem Statement

Retail businesses face challenges in monitoring product availability, identifying low-stock conditions, predicting future product demand, and deciding when to reorder inventory.

Manual shelf inspection can be time-consuming, while inventory decisions based only on historical sales may not reflect the current visible shelf condition.

This project explores how Computer Vision and Machine Learning can support retail inventory monitoring and decision-making.

## 3. Project Objectives

- Detect objects in retail shelf images using YOLOv8.
- Count detected objects in shelf images.
- Estimate horizontal gaps between detected objects.
- Monitor potentially low-stock shelf conditions.
- Store and review previous shelf scans.
- Forecast future sales using historical sales data.
- Calculate reorder points and suggested reorder quantities.
- Provide an interactive dashboard for inventory monitoring.

## 4. Group Members

This project was developed by the following team members:

| No. | Group Member Name | Roll Number |
|---|---|---|
| 1 | [Eisha Kiran] | [F23BARIN1M01106]|
| 2 | [Muhammad Ahmad] | [F23BARIN1M01105] |
| 3 | [Muhammad Mehmood Ayaz] | [F23BARIN1M01085] |
| 4 | [Muhammad Mudassir] | [F23BARIN1M169] |
| 5 | [Sar Buland Ali] | [F23BARIN1M01109] |
| 6 | [Zahra Batool] | [F23BARIN1M01078] |

**Project Supervisor:** [Muzammil Ur Rehman]

**Department:** Department of Artificial Intelligence

**University:** The Islamia University of Bahawalpur (IUB)

---

## 5. Project Structure

```text
Inventory Project/
│
├── .venv/
├── venv/
├── __pycache__/
├── .gitignore
│
├── app.py
├── Retail_Shelf_Monitor_Kaggle_Username_API_Final (1) (1).ipynb
├── analysis.py
├── database.py
├── detector.py
├── viz.py
├── check_environment.py
├── config.toml
├── requirements.txt
│
├── data/
│   ├── README.txt
│   └── retail_shelf.db
│
├── forecasting/
│   ├── __init__.py
│   └── forecast.py
│
├── inventory/
│   ├── __init__.py
│   └── reorder.py
│
├── models/
│   ├── best.pt
│   └── README.txt
│
├── screenshots/
│   ├── Screenshot (178).png
│   ├── Screenshot (197).png
│   ├── Screenshot (198).png
│   ├── Screenshot (199).png
│   ├── Screenshot (200).png
│   └── Screenshot (201).png
│
├── dummy_sales_forecasting_test.csv
├── sales_template.csv
├── 1768553494_3FAtvRxjWk.jpg
├── file.jpg
├── shelf-with-many-different-products-....jpg
└── WhatsApp Image 2026-12-22 at 4.38.24 PM.jpeg
```

**Note:** `.venv`, `venv`, and `__pycache__` are local development folders and should not be uploaded to GitHub.

## 6. Technologies Used

| Category | Technology |
|---|---|
| Programming Language | Python |
| Web Application | Streamlit |
| Object Detection | YOLOv8 |
| Computer Vision | OpenCV |
| Machine Learning | Scikit-learn |
| Forecasting Model | Random Forest Regressor |
| Data Processing | Pandas, NumPy |
| Database | SQLite |
| Development Environment | Visual Studio Code |

## 7. Key Features

### 7.1 AI-Based Shelf Object Detection

- Uses trained YOLOv8 model weights.
- Detects visible objects in retail shelf images.
- Displays bounding boxes around detected objects.
- Supports uploaded shelf images.
- Supports webcam image capture.
- Supports video input with frame sampling.
- Allows users to configure the detection confidence threshold.

### 7.2 Object Counting

The system counts the objects detected by the YOLOv8 model and displays the detection results for shelf monitoring.

### 7.3 Shelf Gap Estimation

The system analyzes horizontal distances between detected objects in the same row to estimate possible empty shelf spaces.

This provides an approximate indication of shelf gaps rather than an exact measurement of empty shelf area.

### 7.4 Low-Stock Monitoring

The application compares the detected object count against a configurable threshold.

If the count is below the selected threshold, the shelf scan can be flagged as potentially low-stock.

### 7.5 Scan History and Database

- Stores previous shelf scan records.
- Uses SQLite for local database storage.
- Displays recent scan history.
- Provides summary information through the application.

### 7.6 Sales Demand Forecasting

The forecasting module uses historical sales data to predict future product demand.

Features include:

- CSV-based sales data input.
- Data processing and feature preparation.
- Random Forest regression.
- Future sales prediction.
- Forecast evaluation using MAE and RMSE.

### 7.7 Inventory Reorder Planning

The inventory module helps calculate:

- Reorder point.
- Inventory position.
- Suggested reorder quantity.

These calculations support stock replenishment decisions.

---

## 8. System Architecture

### 8.1 Computer Vision Workflow

```text
Shelf Image / Webcam / Video
             |
             v
       Image Processing
             |
             v
        YOLOv8 Model
             |
             v
      Object Detection
             |
             v
       Object Counting
             |
             v
       Gap Estimation
             |
             v
       Low-Stock Check
             |
             v
       Save Scan History
             |
             v
      Streamlit Dashboard
```

### 8.2 Sales Forecasting Workflow

```text
Historical Sales CSV
          |
          v
     Data Processing
          |
          v
   Feature Preparation
          |
          v
 Random Forest Regressor
          |
          v
   Demand Forecasting
          |
          v
  Forecast Evaluation
          |
          v
   Inventory Reorder
          |
          v
 Reorder Recommendation
```

**Note:** The Computer Vision and sales forecasting workflows are separate data pipelines in the current implementation. Shelf detection results are not automatically matched with historical sales at product/SKU level.

---

## 9. Project Modules and File Description

| File / Folder | Description |
|---|---|
| `app.py` | Main Streamlit application and user interface. |
| `detector.py` | Loads the YOLO model and performs object detection. |
| `analysis.py` | Performs shelf analysis and gap estimation. |
| `database.py` | Handles SQLite database operations and scan history. |
| `viz.py` | Handles visualization of detection and analysis results. |
| `forecasting/forecast.py` | Implements the sales forecasting workflow. |
| `inventory/reorder.py` | Implements inventory reorder calculations. |
| `check_environment.py` | Checks the project environment and dependencies. |
| `config.toml` | Project configuration file. |
| `requirements.txt` | Contains Python dependencies. |
| `models/best.pt` | Trained YOLO model weights. |
| `data/retail_shelf.db` | Local SQLite database. |
| `sales_template.csv` | Template for preparing sales data. |
| `dummy_sales_forecasting_test.csv` | Sample test data for forecasting. |

---

## 10. Dataset and Input Data

### 10.1 SKU-110K

SKU-110K is a retail shelf dataset used for training and evaluating object detection models.

It contains retail shelf images with annotated object bounding boxes.

The project uses trained YOLOv8 weights for shelf object detection.

### 10.2 Historical Sales Data

The forecasting module accepts historical sales data through CSV files.

The expected columns are:

- `date`
- `product_id`
- `units_sold`

### 10.3 Sales Input Files

**sales_template.csv**

A template for preparing sales data in the required format.

**dummy_sales_forecasting_test.csv**

A sample test dataset for experimenting with the forecasting module.

---

## 11. Installation and Setup

### Requirements

- Python 3.11 or 3.12
- pip
- Git
- Required Python libraries
- Trained YOLO model weights

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY-NAME.git
```

### Step 2: Open the Project Folder

```bash
cd "YOUR-REPOSITORY-NAME"
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

For Windows:

```bash
.venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Check the Environment

```bash
python check_environment.py
```

### Step 7: Add YOLO Model Weights

Place the trained model file inside:

```text
models/best.pt
```

The model weights should be obtained separately if they are not included in the repository.

---

## 12. Run the Application

Start the Streamlit application using:

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

---

## 13. How to Use the Application

1. Run the Streamlit application.
2. Open the shelf monitoring interface.
3. Upload a shelf image, capture an image using the webcam, or provide a supported video.
4. Adjust the detection confidence threshold if required.
5. Run object detection.
6. Review detected objects and their bounding boxes.
7. Check the estimated shelf gaps and low-stock status.
8. Review previous scans through the dashboard.
9. Upload historical sales data for demand forecasting.
10. Generate future sales predictions.
11. Review forecasting evaluation metrics.
12. Use the reorder planner to calculate inventory replenishment recommendations.

---

## 14. Sales CSV Format

The sales CSV should contain the following columns:

```csv
date,product_id,units_sold
2026-01-01,P001,15
2026-01-02,P001,18
2026-01-03,P001,12
2026-01-04,P001,20
2026-01-05,P001,17
```

Use at least 35 daily records per product for forecasting. A minimum of 42 records is recommended for a seven-day holdout evaluation.

---

## 15. Model Evaluation

### 15.1 Object Detection

The following metrics can be used to evaluate the detection model:

- Precision
- Recall
- mAP@50
- mAP@50-95
- Object counting error

### 15.2 Sales Forecasting

The forecasting model can be evaluated using:

**MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted sales.

**RMSE (Root Mean Squared Error):** Measures prediction error while penalizing larger errors more strongly.

Actual experimental results should be added after evaluation. Performance values should only be reported when measured through the evaluation process.

---

## 16. Database

The project uses SQLite for storing shelf scan records.

Database location:

```text
data/retail_shelf.db
```

The database is initialized and managed through `database.py`.

The database file is local application data and does not need to be included in the public GitHub repository.

---

## 17. Application Screenshots

The following screenshots demonstrate the application interface and its functionality.

<!-- SCREENSHOT 1:
Screenshot (178).png
Place this image here.
Check what the image displays and update the caption accordingly.
For example: Main Application Interface, Dashboard, or Shelf Monitoring.
-->

### Application Screenshot 1

![Application Screenshot 1](<screenshots/Screenshot (178).png>)

<!-- SCREENSHOT 2:
Screenshot (197).png
Place this image here.
If it shows image upload, use the caption "Shelf Image Upload".
If it shows object detection, use "Object Detection Results".
-->

### Application Screenshot 2

![Application Screenshot 2](<screenshots/Screenshot (197).png>)

<!-- SCREENSHOT 3:
Screenshot (198).png
Place this image here.
If it shows bounding boxes or detected object counts, use the caption "YOLOv8 Object Detection".
-->

### Application Screenshot 3

![Application Screenshot 3](<screenshots/Screenshot (198).png>)

<!-- SCREENSHOT 4:
Screenshot (199).png
Place this image here.
If it shows gap estimation or low-stock results, use the relevant feature name as the caption.
-->

### Application Screenshot 4

![Application Screenshot 4](<screenshots/Screenshot (199).png>)

<!-- SCREENSHOT 5:
Screenshot (200).png
Place this image here.
If it shows sales data, forecasting results, or a chart, use the relevant caption.
-->

### Application Screenshot 5

![Application Screenshot 5](<screenshots/Screenshot (200).png>)

<!-- SCREENSHOT 6:
Screenshot (201).png
Place this image here.
If it shows reorder calculations, scan history, or another dashboard, use the relevant caption.
-->

### Application Screenshot 6

![Application Screenshot 6](<screenshots/Screenshot (201).png>)

---

## 18. Limitations

- The detection model identifies generic objects rather than every individual product brand or SKU.
- Visible shelf object count does not represent total store inventory.
- Backroom inventory is not automatically included in shelf image analysis.
- Shelf gap estimates are approximate.
- Detection quality depends on image quality, lighting, occlusion, and camera angle.
- Forecasting accuracy depends on the quality and quantity of historical sales data.
- Shelf image data and sales records are separate sources in the current implementation.

---

## 19. Future Enhancements

- Product-level SKU identification.
- Improved shelf vacancy segmentation.
- Integration with real store inventory databases.
- Improved demand forecasting models.
- Automated low-stock notifications.
- Multi-store inventory monitoring.
- Product-level integration between shelf detection and historical sales.
- Cloud-based deployment.

---

## 20. Conclusion

The AI-Based Smart Inventory Management System demonstrates the use of Computer Vision, Machine Learning, and inventory planning techniques in the retail domain.

By combining shelf object detection, approximate gap analysis, demand forecasting, and reorder calculations, the project provides a software-based approach to support retail inventory monitoring and replenishment decisions.

The project also provides a foundation for future improvements, including SKU-level identification, integrated inventory data, and more advanced forecasting methods.

---

