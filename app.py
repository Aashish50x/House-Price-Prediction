import json
import os
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'house_price_model.pkl')
DATA_PATH = os.path.join(BASE_DIR, 'house_data.csv')
METRICS_PATH = os.path.join(BASE_DIR, 'model_info.json')

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, 'templates'))

VALID_CITIES = [
    'Mumbai', 'Delhi', 'Bangalore', 'Hyderabad', 'Chennai',
    'Pune', 'Ahmedabad', 'Kolkata', 'Surat', 'Jaipur',
]
VALID_PROPERTY_TYPES = ['Apartment', 'Independent House', 'Villa']
VALID_FURNISHINGS = ['Unfurnished', 'Semi-furnished', 'Fully-furnished']
VALID_PARKING = ['Yes', 'No']


def indian_format(number):
    """Format an integer or float using the Indian numbering system (lakhs/crores)."""
    rounded = int(round(float(number)))
    sign = "-" if rounded < 0 else ""
    num_str = str(abs(rounded))
    if len(num_str) <= 3:
        return f"{sign}{num_str}"
    last_three = num_str[-3:]
    other_digits = num_str[:-3]
    chunks = []
    while len(other_digits) > 2:
        chunks.insert(0, other_digits[-2:])
        other_digits = other_digits[:-2]
    if other_digits:
        chunks.insert(0, other_digits)
    return f"{sign}{','.join(chunks)},{last_three}"


def format_indian_short(number):
    """Return a concise Cr / Lakhs representation alongside exact figures."""
    val = float(number)
    if val >= 1e7:
        return f"₹ {val / 1e7:.2f} Cr"
    if val >= 1e5:
        return f"₹ {val / 1e5:.2f} Lakhs"
    return f"₹ {indian_format(val)}"


def load_model():
    """Load the trained scikit-learn pipeline."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at '{MODEL_PATH}'. Run 'predict_house_price.py' first."
        )
    return joblib.load(MODEL_PATH)


def load_model_info():
    """Load saved evaluation metrics if available."""
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {
        'best_model': 'Random Forest',
        'r2_score': None,
        'records': 0,
        'missing_values_handled': 0,
    }


def load_cleaned_dataset():
    """Load house_data.csv, impute missing values cleanly, and compute market rates."""
    if not os.path.exists(DATA_PATH):
        return pd.DataFrame(), 0, []

    raw_df = pd.read_csv(DATA_PATH)
    missing_fixed = int(raw_df.isna().sum().sum())

    clean_df = raw_df.copy()
    for col in ['BHK', 'Size_sqft', 'Floors', 'Bathrooms', 'Age_years']:
        if col in clean_df.columns and clean_df[col].isna().any():
            clean_df[col] = clean_df[col].fillna(clean_df[col].median())
    for col in ['City', 'Furnishing', 'Property_Type', 'Parking']:
        if col in clean_df.columns and clean_df[col].isna().any():
            clean_df[col] = clean_df[col].fillna(clean_df[col].mode()[0])

    clean_df['Size_sqft'] = clean_df['Size_sqft'].round(0).astype(int)
    clean_df['Age_years'] = clean_df['Age_years'].round(0).astype(int)
    clean_df['Rate_per_sqft'] = (clean_df['Price'] / clean_df['Size_sqft']).round(0).astype(int)

    # Compute live average rate per sq.ft for each city from the dataset
    city_avgs = (
        clean_df.groupby('City')['Rate_per_sqft']
        .mean()
        .sort_values(ascending=False)
    )
    market_rates = [
        {
            'city': city,
            'rate': int(round(avg / 50.0) * 50),
            'formatted_rate': indian_format(int(round(avg / 50.0) * 50)),
        }
        for city, avg in city_avgs.items()
    ]

    return clean_df, missing_fixed, market_rates


model = load_model()
model_info = load_model_info()
cleaned_df, missing_values_fixed, market_rates = load_cleaned_dataset()


def parse_positive_int(form, field, label, min_val, max_val):
    """Validate and parse an integer field within [min_val, max_val]."""
    raw = form.get(field, '').strip()
    if raw == '':
        raise ValueError(f"Please enter a value for {label}.")
    try:
        value = int(float(raw))
    except ValueError as exc:
        raise ValueError(f"{label} must be a valid whole number.") from exc
    if value < min_val or value > max_val:
        raise ValueError(f"{label} must be between {min_val} and {max_val}.")
    return value


@app.route('/')
def home():
    return render_template(
        'index.html',
        cities=VALID_CITIES,
        market_rates=market_rates,
        model_info=model_info,
    )


@app.route('/predict', methods=['POST'])
def predict():
    try:
        city = request.form.get('city', '').strip()
        property_type = request.form.get('property_type', '').strip()
        furnishing = request.form.get('furnishing', '').strip()
        parking = request.form.get('parking', '').strip()

        if city not in VALID_CITIES:
            raise ValueError("Please choose a valid city.")
        if property_type not in VALID_PROPERTY_TYPES:
            raise ValueError("Please choose a valid property type.")
        if furnishing not in VALID_FURNISHINGS:
            raise ValueError("Please choose a valid furnishing status.")
        if parking not in VALID_PARKING:
            raise ValueError("Please choose whether parking is available.")

        bhk = parse_positive_int(request.form, 'bhk', 'Bedrooms (BHK)', 1, 15)
        size_sqft = parse_positive_int(request.form, 'size_sqft', 'Total Area (Sq.Ft)', 100, 50000)
        bathrooms = parse_positive_int(request.form, 'bathrooms', 'Bathrooms', 1, 15)
        floors = parse_positive_int(request.form, 'floors', 'Floors', 1, 100)
        age_years = parse_positive_int(request.form, 'age_years', 'Age of Property (Years)', 0, 150)

        features_df = pd.DataFrame([{
            'BHK': bhk,
            'City': city,
            'Size_sqft': size_sqft,
            'Floors': floors,
            'Bathrooms': bathrooms,
            'Furnishing': furnishing,
            'Property_Type': property_type,
            'Age_years': age_years,
            'Parking': parking,
        }])

        prediction = max(0.0, float(model.predict(features_df)[0]))
        per_sqft = prediction / size_sqft
        low_est = prediction * 0.95
        high_est = prediction * 1.05

        return jsonify({
            'success': True,
            'price': f"₹ {indian_format(prediction)}",
            'short_price': format_indian_short(prediction),
            'price_per_sqft': f"₹ {indian_format(per_sqft)} / sq.ft",
            'range_low': f"₹ {indian_format(low_est)}",
            'range_high': f"₹ {indian_format(high_est)}",
        })

    except ValueError as err:
        return jsonify({'success': False, 'error': str(err)}), 400
    except Exception as exc:
        return jsonify({'success': False, 'error': f"Prediction failed: {exc}"}), 500


@app.route('/dataset')
def dataset():
    selected_city = request.args.get('city', '').strip()
    try:
        limit = min(max(int(request.args.get('limit', 100)), 10), 500)
    except ValueError:
        limit = 100

    view_df = cleaned_df
    if selected_city and selected_city in VALID_CITIES:
        view_df = cleaned_df[cleaned_df['City'] == selected_city]
    else:
        selected_city = ''

    sample_df = view_df.head(limit).copy()
    records = []
    for _, row in sample_df.iterrows():
        records.append({
            'BHK': int(row['BHK']),
            'City': row['City'],
            'Size_sqft': indian_format(row['Size_sqft']),
            'Floors': int(row['Floors']),
            'Bathrooms': int(row['Bathrooms']),
            'Furnishing': row['Furnishing'],
            'Property_Type': row['Property_Type'],
            'Age_years': int(row['Age_years']),
            'Parking': row['Parking'],
            'Rate_per_sqft': f"₹ {indian_format(row['Rate_per_sqft'])}",
            'Price': f"₹ {indian_format(row['Price'])}",
        })

    avg_price = view_df['Price'].mean() if not view_df.empty else 0

    return render_template(
        'dataset.html',
        rows=records,
        total_records=len(cleaned_df),
        filtered_records=len(view_df),
        shown_records=len(records),
        missing_fixed=missing_values_fixed,
        avg_price_short=format_indian_short(avg_price),
        cities=VALID_CITIES,
        selected_city=selected_city,
        limit=limit,
        model_info=model_info,
    )


if __name__ == "__main__":
    # Run the app on port 8080 to avoid macOS AirPlay conflicts
    app.run(host='0.0.0.0', port=8080, debug=True)
