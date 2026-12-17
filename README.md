# EstateVal: Premium House Price Predictor 🏡✨

EstateVal is an end-to-end Machine Learning web application that predicts residential real estate prices across 10 major Indian cities. Powered by a tuned Random Forest pipeline and wrapped in a responsive dark-and-gold glassmorphic UI, it evaluates property values from city, property type, square footage, BHK, bathrooms, floors, age, furnishing, and parking.

## 🚀 Features

*   **Tuned Machine Learning Pipeline**: Compares Linear Regression, Decision Tree, and a tuned Random Forest Regressor (`R-squared = 0.9891` on the 15,000-record dataset) using `scikit-learn` `ColumnTransformer` + `Pipeline`.
*   **Indian Currency Formatting**: Displays exact valuations in the Indian Numbering System (e.g., `₹ 1,88,94,686`), alongside Crores/Lakhs shorthand, price per sq.ft, and an estimated valuation range.
*   **Dynamic Market Current Rate Panel**: Computes live city-wise average rates per sq.ft directly from `house_data.csv` inside a compact scrollable widget—tapping any city automatically selects it in the form.
*   **Cleaned Dataset Explorer (`/dataset`)**: Imputes missing values, formats prices in Indian style, displays dataset & model summary metrics, and supports filtering by city and row count.
*   **Responsive & Mobile Friendly**: Automatically adapts from corner-docked widgets on wide desktops to overlap-free stacked cards on laptops, tablets, and mobile phones.
*   **Input Validation**: Validates form submissions on both client and server with inline error feedback.

## 📁 Project Structure

*   `generate_data.py`: Generates 15,000 synthetic Indian real-estate listings across 10 cities with correlated property features and realistic market pricing.
*   `predict_house_price.py`: Loads `house_data.csv`, handles missing values and categorical encoding, trains/evaluates Linear Regression, Decision Tree, and Random Forest, and saves `house_price_model.pkl` plus `model_info.json`.
*   `app.py`: Flask backend serving the valuation engine (`/`), prediction API (`/predict`), and cleaned dataset explorer (`/dataset`) on port `8080`.
*   `templates/index.html`: Responsive main valuation UI.
*   `templates/dataset.html`: Responsive cleaned dataset viewer with city and row filters.
*   `house_data.csv`: Generated 15,000-row dataset.
*   `house_price_model.pkl`: Compressed trained Random Forest pipeline.
*   `model_info.json`: Saved evaluation metrics (`r2_score`, `mae`, `rmse`, `records`, `missing_values_handled`).

## 💻 How to Run It

1. **Install Dependencies**
   ```bash
   pip install pandas numpy scikit-learn flask joblib
   ```

2. **(Optional) Regenerate Data and Retrain**
   ```bash
   python generate_data.py
   python predict_house_price.py
   ```

3. **Start the Web Server**
   Runs on port `8080` to avoid macOS AirPlay conflicts on port `5000`:
   ```bash
   python app.py
   ```

4. **Access the App**
   Open your browser and navigate to `http://localhost:8080`.

---
*Precise real estate estimates powered by Aashish.*
