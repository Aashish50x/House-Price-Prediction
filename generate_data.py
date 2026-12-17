import os
import numpy as np
import pandas as pd


def generate_dataset(n_samples=15000, seed=42):
    """Generate a realistic synthetic Indian real estate dataset."""
    np.random.seed(seed)

    cities = [
        'Mumbai', 'Delhi', 'Bangalore', 'Hyderabad', 'Chennai',
        'Pune', 'Ahmedabad', 'Kolkata', 'Surat', 'Jaipur'
    ]
    furnishing_types = ['Unfurnished', 'Semi-furnished', 'Fully-furnished']
    property_types = ['Apartment', 'Independent House', 'Villa']

    # Realistic base rate per sq.ft in INR for each city
    city_base_sqft_rate = {
        'Mumbai': 22500,
        'Delhi': 13500,
        'Bangalore': 11200,
        'Hyderabad': 9800,
        'Chennai': 9000,
        'Pune': 8500,
        'Ahmedabad': 7600,
        'Kolkata': 7200,
        'Surat': 6700,
        'Jaipur': 6200,
    }

    bhk = np.random.randint(1, 6, n_samples)
    city = np.random.choice(cities, n_samples)
    property_type = np.random.choice(property_types, n_samples, p=[0.6, 0.25, 0.15])
    furnishing = np.random.choice(furnishing_types, n_samples, p=[0.35, 0.4, 0.25])
    parking = np.random.choice(['Yes', 'No'], n_samples, p=[0.7, 0.3])

    # Keep Size_sqft correlated with BHK for realistic properties
    base_size = bhk * np.random.randint(420, 750, n_samples) + np.random.randint(150, 500, n_samples)
    size_sqft = np.clip(base_size, 450, 5500).astype(float)

    # Keep Bathrooms correlated with BHK
    bathrooms = np.clip(bhk - np.random.choice([0, 1], n_samples, p=[0.7, 0.3]), 1, 6)

    # Floors: apartments tend to have more floors than villas/independent houses
    floors = np.where(
        property_type == 'Apartment',
        np.random.randint(1, 21, n_samples),
        np.random.randint(1, 5, n_samples),
    )
    age_years = np.random.randint(0, 30, n_samples).astype(float)

    df = pd.DataFrame({
        'BHK': bhk,
        'City': city,
        'Size_sqft': size_sqft,
        'Floors': floors,
        'Bathrooms': bathrooms,
        'Furnishing': furnishing,
        'Property_Type': property_type,
        'Age_years': age_years,
        'Parking': parking,
    })

    # Compute realistic price before injecting missing values
    city_rate = df['City'].map(city_base_sqft_rate)
    type_multiplier = df['Property_Type'].map({
        'Apartment': 1.00,
        'Independent House': 1.12,
        'Villa': 1.25,
    })
    furnishing_multiplier = df['Furnishing'].map({
        'Unfurnished': 1.00,
        'Semi-furnished': 1.08,
        'Fully-furnished': 1.18,
    })

    # Age depreciation (~1% per year up to 25% max)
    age_factor = 1.0 - np.minimum(df['Age_years'] * 0.01, 0.25)

    # Floor & amenity adjustments
    floor_premium = np.where(df['Property_Type'] == 'Apartment', df['Floors'] * 35000, df['Floors'] * 120000)
    bathroom_premium = df['Bathrooms'] * 180000
    parking_premium = np.where(df['Parking'] == 'Yes', 450000, 0)
    bhk_premium = df['BHK'] * 300000

    raw_price = (
        (df['Size_sqft'] * city_rate * type_multiplier * furnishing_multiplier * age_factor)
        + bhk_premium
        + bathroom_premium
        + floor_premium
        + parking_premium
    )

    # Add modest realistic market variance (~3% relative noise)
    noise = np.random.normal(0, raw_price * 0.03)
    df['Price'] = np.maximum(raw_price + noise, 1000000).round(2)

    # Introduce missing values to demonstrate data cleaning in the ML pipeline
    df.loc[np.random.choice(n_samples, 30, replace=False), 'Age_years'] = np.nan
    df.loc[np.random.choice(n_samples, 15, replace=False), 'Size_sqft'] = np.nan

    return df


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(base_dir, 'house_data.csv')
    dataset = generate_dataset()
    dataset.to_csv(output_path, index=False)
    print(f"Data generated successfully at {output_path} ({len(dataset)} records).")
