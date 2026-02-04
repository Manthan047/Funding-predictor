from flask import Flask, render_template, request
import joblib
import pandas as pd
import os
import numpy as np
import logging
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Set up logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Load the model
try:
    logger.info("Attempting to load the model...")
    model = joblib.load('funding_predictor_model.pkl')
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Error loading model: {str(e)}")
    model = None

# Sample data for visualizations (in a real app, this would come from your database)
def get_sample_data():
    # Industry data
    industries = ['Technology', 'Healthcare', 'Finance', 'Education', 'E-commerce', 'Real Estate', 'Manufacturing']
    funding_by_industry = [2500000, 1800000, 3200000, 1500000, 2800000, 1200000, 2000000]
    
    # City data
    cities = ['Bangalore', 'Mumbai', 'Delhi', 'Hyderabad', 'Chennai', 'Pune', 'Kolkata']
    funding_by_city = [3500000, 2800000, 2500000, 1800000, 1500000, 1200000, 1000000]
    
    # Investment type data
    investment_types = ['Seed', 'Series A', 'Series B', 'Series C', 'Series D', 'Series E']
    funding_by_type = [500000, 1500000, 3000000, 5000000, 8000000, 12000000]
    
    # Time series data (monthly)
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    funding_trend = [1800000, 2100000, 1900000, 2300000, 2600000, 2400000, 2800000, 3100000, 2900000, 3200000, 3500000, 3300000]
    
    return {
        'industries': industries,
        'funding_by_industry': funding_by_industry,
        'cities': cities,
        'funding_by_city': funding_by_city,
        'investment_types': investment_types,
        'funding_by_type': funding_by_type,
        'months': months,
        'funding_trend': funding_trend
    }

# Generate charts
def generate_charts():
    data = get_sample_data()
    charts = {}
    
    # 1. Bar chart for funding by industry
    fig1 = px.bar(
        x=data['industries'], 
        y=data['funding_by_industry'],
        title='Average Funding by Industry',
        labels={'x': 'Industry', 'y': 'Funding Amount ($)'},
        color_discrete_sequence=['#007bff']
    )
    charts['industry_chart'] = fig1.to_html(full_html=False)
    
    # 2. Bar chart for funding by city
    fig2 = px.bar(
        x=data['cities'], 
        y=data['funding_by_city'],
        title='Average Funding by City',
        labels={'x': 'City', 'y': 'Funding Amount ($)'},
        color_discrete_sequence=['#28a745']
    )
    charts['city_chart'] = fig2.to_html(full_html=False)
    
    # 3. Bar chart for funding by investment type
    fig3 = px.bar(
        x=data['investment_types'], 
        y=data['funding_by_type'],
        title='Average Funding by Investment Type',
        labels={'x': 'Investment Type', 'y': 'Funding Amount ($)'},
        color_discrete_sequence=['#dc3545']
    )
    charts['investment_chart'] = fig3.to_html(full_html=False)
    
    # 4. Line chart for funding trend
    fig4 = px.line(
        x=data['months'], 
        y=data['funding_trend'],
        title='Funding Trend (Monthly)',
        labels={'x': 'Month', 'y': 'Funding Amount ($)'},
        markers=True
    )
    charts['trend_chart'] = fig4.to_html(full_html=False)
    
    # 5. Pie chart for industry distribution
    fig5 = px.pie(
        values=data['funding_by_industry'], 
        names=data['industries'],
        title='Funding Distribution by Industry',
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    charts['pie_chart'] = fig5.to_html(full_html=False)
    
    # 6. Scatter plot for city vs industry funding
    # Create a more complex dataset for this
    cities = data['cities']
    industries = data['industries']
    funding_data = []
    
    for city in cities:
        for industry in industries:
            # Generate some random variation
            base_funding = data['funding_by_city'][cities.index(city)] * 0.5 + data['funding_by_industry'][industries.index(industry)] * 0.5
            variation = np.random.uniform(0.7, 1.3)
            funding_data.append({
                'city': city,
                'industry': industry,
                'funding': base_funding * variation
            })
    
    df = pd.DataFrame(funding_data)
    fig6 = px.scatter(
        df, 
        x='city', 
        y='industry',
        size='funding',
        color='funding',
        title='Funding Heat Map: City vs Industry',
        labels={'city': 'City', 'industry': 'Industry', 'funding': 'Funding Amount ($)'},
        color_continuous_scale='Viridis'
    )
    charts['heatmap_chart'] = fig6.to_html(full_html=False)
    
    return charts

@app.route('/test')
def test():
    logger.info("Test route accessed")
    return "Flask application is working correctly!"

@app.route('/')
def home():
    logger.info("Home route accessed")
    try:
        charts = generate_charts()
        return render_template('index.html', charts=charts)
    except Exception as e:
        logger.error(f"Error rendering template: {str(e)}")
        return f"Error: {str(e)}", 500

@app.route('/predict', methods=['POST'])
def predict():
    logger.info("Predict route accessed")
    try:
        # Get form data
        industry = request.form['industry']
        subvertical = request.form['subvertical']
        city = request.form['city']
        investment_type = request.form['investment_type']
        year = int(request.form['year'])
        month = int(request.form['month'])
        day = int(request.form['day'])
        
        logger.info(f"Form data received: industry={industry}, subvertical={subvertical}, city={city}, investment_type={investment_type}, date={year}-{month}-{day}")
        
        # Create input data with all required columns
        input_data = pd.DataFrame([{
            'Industry Vertical': industry,
            'SubVertical': subvertical,
            'City  Location': city,
            'InvestmentnType': investment_type,
            'year': year,
            'month': month,
            'day': day,
            # Add missing columns that the model expects
            'amount_usd': 0,  # This is the target variable, will be ignored in prediction
            'indu': 0,  # Add any other missing columns with default values
        }])
        
        logger.info(f"Input data created: {input_data}")
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        
        logger.info(f"Prediction made: {prediction}")
        
        # Format prediction text
        prediction_text = f"Predicted Funding Amount: ${prediction:,.2f}"
        
        # Generate charts
        charts = generate_charts()
        
        # Create a comparison chart for the specific prediction
        data = get_sample_data()
        
        # Find the industry and city in our sample data
        industry_idx = data['industries'].index(industry) if industry in data['industries'] else 0
        city_idx = data['cities'].index(city) if city in data['cities'] else 0
        investment_idx = data['investment_types'].index(investment_type) if investment_type in data['investment_types'] else 0
        
        # Get the average funding for this industry, city, and investment type
        avg_industry_funding = data['funding_by_industry'][industry_idx]
        avg_city_funding = data['funding_by_city'][city_idx]
        avg_investment_funding = data['funding_by_type'][investment_idx]
        
        # Create a comparison chart
        fig_compare = go.Figure(data=[
            go.Bar(name='Your Prediction', x=['Your Prediction'], y=[prediction], marker_color='#007bff'),
            go.Bar(name='Industry Average', x=['Industry Average'], y=[avg_industry_funding], marker_color='#28a745'),
            go.Bar(name='City Average', x=['City Average'], y=[avg_city_funding], marker_color='#dc3545'),
            go.Bar(name='Investment Type Average', x=['Investment Type Average'], y=[avg_investment_funding], marker_color='#ffc107')
        ])
        
        fig_compare.update_layout(
            title='Your Prediction vs. Industry Averages',
            xaxis_title='Category',
            yaxis_title='Funding Amount ($)',
            barmode='group'
        )
        
        comparison_chart = fig_compare.to_html(full_html=False)
        
        return render_template('index.html', prediction_text=prediction_text, charts=charts, comparison_chart=comparison_chart)
    
    except Exception as e:
        logger.error(f"Error in predict route: {str(e)}")
        return render_template('index.html', prediction_text=f"Error: {str(e)}")

if __name__ == '__main__':
    logger.info("Starting Flask application")
    app.run(debug=True, host='0.0.0.0', port=8080)
