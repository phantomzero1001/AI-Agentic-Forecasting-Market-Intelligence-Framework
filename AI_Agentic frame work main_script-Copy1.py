from autogen import AssistantAgent, UserProxyAgent
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import pandas as pd
import numpy as np
from collections import defaultdict
import autogen
import os
import requests
from datetime import datetime
from dateutil import parser
from autogen import AssistantAgent, UserProxyAgent, GroupChat, GroupChatManager
from autogen import UserProxyAgent, AssistantAgent
from typing import Tuple
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")
import json
import time
from datetime import timedelta


# Load the API key information from the JSON file
with open('Google_API_info.json', 'r') as json_file:
    api_key_info = json.load(json_file)

# Example usage of the API key information
# def use_api_key(api_key_info):
api_key = api_key_info['api_key']
search_engine_id = api_key_info['search_engine_id']
# print(f"Using API key: {api_key}")
# print(f"Using API secret: {search_engine_id}")


# Disable Docker usage in AutoGen
os.environ["AUTOGEN_USE_DOCKER"] = "False"

out_dir = 'C:\\Users\\bhsh1004\\Desktop\\NOTEBOOKS_TESTS\\Hack_Fest_2025\\ouptut\\'


path1 = r'C:\Users\bhsh1004\Downloads\Synergistic Agents Teams Channel\us_spirits_purchase_data.csv'
path2 = r'C:\Users\bhsh1004\Downloads\Synergistic Agents Teams Channel\clusters.csv'
path3 = r'C:\Users\bhsh1004\Downloads\Synergistic Agents Teams Channel\products.csv'

print('Reading datasets ...')
df1 = pd.read_csv(path1)
df2 = pd.read_csv(path2)
df3 = pd.read_csv(path3)
print()
print('Merging datasets ...')
# Merging datasets
df_merged_1 = pd.merge(df1, df2, on='ClusterId', how='left')
df_final = pd.merge(df_merged_1, df3, on='SingleBuyProductItemId', how='left')

#convert to datetime
df_final['DateKey'] = pd.to_datetime(df_final['DateKey'], format='mixed')

#Replacing null values with 0
df_final.fillna(0, inplace=True)
print()
print('Merging completed ...')
print()
# Aggregating data by column info
agg_column = 'Manufacturer' 



start = 'Y'

while start == 'Y':
    start_time = time.time()
    df_agg = df_final.groupby(['DateKey', agg_column])[['PurchaseValue', 'PurchaseVolume']].sum().reset_index()
    df_agg['PurchaseValue']=df_agg['PurchaseValue'].astype(int)
    df_agg['PurchaseVolume']=df_agg['PurchaseVolume'].astype(int)

    print('Choose any manufacturer from Below : ')
    print()
    print(df_agg['Manufacturer'].unique().tolist())
    print()
    value = input('Enter a manufacturer name :')
    price_adjustment  = input('Enter Price_adjustment % change :')
    #price_elasticity = input('Enter Price_elasticity -')
    price_elasticity = -0.5
    forecast_months = input('Enter forecast_months :')
    print()
    
    
    df_agg = df_agg[df_agg[agg_column] == value]
    
    # Function to impute zero values with the median of the column
    def impute_zeros_with_median(df, column):
        median_value = df[column].replace(0, np.nan).median()
        df[column] = df[column].replace(0, median_value)
        return df
    
    df_agg = impute_zeros_with_median(df_agg, 'PurchaseValue')
    df_agg = impute_zeros_with_median(df_agg, 'PurchaseVolume')
    
    # Convert to Markdown table
    df_agg_check = df_agg.to_markdown(index=False)
    
    
    # def forecast_with_price_elasticity(
    #     df: pd.DataFrame,
    #     forecast_months: int,
    #     price_adjustment: float,
    #     price_elasticity: float
    # ) -> pd.DataFrame:
    
    def forecast_with_price_elasticity(df, price_adjustment, price_elasticity,forecast_months): ##-> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        df = df.copy()
    
        # Convert DateKey to datetime
        df['DateKey'] = pd.to_datetime(df['DateKey'])
    
        # Set DateKey as index
        df.set_index('DateKey', inplace=True)
    
        # Resample to monthly data
        monthly_data = df[['PurchaseValue', 'PurchaseVolume']].resample('M').sum()
        monthly_data['PurchaseValue'] = monthly_data['PurchaseValue'].astype('int')
        monthly_data['PurchaseVolume'] = monthly_data['PurchaseVolume'].astype('int')
    
        # Adjust prices based on user input
        monthly_data['AdjustedPurchaseValue'] = monthly_data['PurchaseValue'] * (1 + price_adjustment / 100)
    
        # Adjust volumes based on price elasticity
        monthly_data['AdjustedPurchaseVolume'] = monthly_data['PurchaseVolume'] * (1 + price_elasticity * (price_adjustment / 100))
    
        # Forecasting model for original data
        model_value = ExponentialSmoothing(monthly_data['PurchaseValue'], trend='add', seasonal='add', seasonal_periods=12).fit()
        model_volume = ExponentialSmoothing(monthly_data['PurchaseVolume'], trend='add', seasonal='add', seasonal_periods=12).fit()
    
        # Forecasting model for adjusted data
        model_adjusted_value = ExponentialSmoothing(monthly_data['AdjustedPurchaseValue'], trend='add', seasonal='add', seasonal_periods=12).fit()
        model_adjusted_volume = ExponentialSmoothing(monthly_data['AdjustedPurchaseVolume'], trend='add',seasonal='add', seasonal_periods=12).fit()
    
        # Forecast for the next 6 months
        forecast_period = forecast_months
        forecast_value = model_value.forecast(forecast_period)
        forecast_volume = model_volume.forecast(forecast_period)
        forecast_adjusted_value = model_adjusted_value.forecast(forecast_period)
        forecast_adjusted_volume = model_adjusted_volume.forecast(forecast_period)
    
        # Combine forecast results
        forecast_dates = pd.date_range(start=monthly_data.index[-1] + pd.DateOffset(months=1), periods=forecast_period, freq='M')
        forecast_df = pd.DataFrame({
            'ForecastPurchaseValue': forecast_value,
            'ForecastPurchaseVolume': forecast_volume,
            'AdjustedForecastPurchaseValue': forecast_adjusted_value,
            'AdjustedForecastPurchaseVolume': forecast_adjusted_volume
        }, index=forecast_dates)

        # forecast_df['ForecastPurchaseValue'] = forecast_df['ForecastPurchaseValue'].apply(lambda x: f"{x:.3f}")
        # forecast_df['ForecastPurchaseVolume'] = forecast_df['ForecastPurchaseVolume'].apply(lambda x: f"{x:.3f}")
    
        # forecast_df['AdjustedForecastPurchaseVolume'] = forecast_df['AdjustedForecastPurchaseVolume'].apply(lambda x: f"{x:.3f}")
        # forecast_df['AdjustedForecastPurchaseValue'] = forecast_df['AdjustedForecastPurchaseValue'].apply(lambda x: f"{x:.3f}")

# ## Data conversion to int
#         forecast_df['ForecastPurchaseValue'] = forecast_df['ForecastPurchaseValue'].astype('int')
#         forecast_df['ForecastPurchaseVolume'] = forecast_df['ForecastPurchaseVolume'].apply('int')
#         forecast_df['AdjustedForecastPurchaseVolume'] = forecast_df['AdjustedForecastPurchaseVolume'].astype('int')
#         forecast_df['AdjustedForecastPurchaseValue'] = forecast_df['AdjustedForecastPurchaseValue'].astype('int')
        

        # Calculate accuracy metrics
        mae_value = mean_absolute_error(monthly_data['PurchaseValue'], model_value.fittedvalues)
        mse_value = mean_squared_error(monthly_data['PurchaseValue'], model_value.fittedvalues)
        mae_volume = mean_absolute_error(monthly_data['PurchaseVolume'], model_volume.fittedvalues)
        mse_volume = mean_squared_error(monthly_data['PurchaseVolume'], model_volume.fittedvalues)
    
        mae_adjusted_value = mean_absolute_error(monthly_data['AdjustedPurchaseValue'], model_adjusted_value.fittedvalues)
        mse_adjusted_value = mean_squared_error(monthly_data['AdjustedPurchaseValue'], model_adjusted_value.fittedvalues)
        mae_adjusted_volume = mean_absolute_error(monthly_data['AdjustedPurchaseVolume'], model_adjusted_volume.fittedvalues)
        mse_adjusted_volume = mean_squared_error(monthly_data['AdjustedPurchaseVolume'], model_adjusted_volume.fittedvalues)
    
        # Calculate accuracy percentages
        accuracy_value = 100 - (mae_value / monthly_data['PurchaseValue'].mean() * 100)
        accuracy_volume = 100 - (mae_volume / monthly_data['PurchaseVolume'].mean() * 100)
        accuracy_adjusted_value = 100 - (mae_adjusted_value / monthly_data['AdjustedPurchaseValue'].mean() * 100)
        accuracy_adjusted_volume = 100 - (mae_adjusted_volume / monthly_data['AdjustedPurchaseVolume'].mean() * 100)
    
        # Apply Ljung-Box test for residuals
        lb_value = acorr_ljungbox(model_value.resid, lags=[10], return_df=True)
        lb_volume = acorr_ljungbox(model_volume.resid, lags=[10], return_df=True)
        lb_adjusted_value = acorr_ljungbox(model_adjusted_value.resid, lags=[10], return_df=True)
        lb_adjusted_volume = acorr_ljungbox(model_adjusted_volume.resid, lags=[10], return_df=True)
    
        # Print accuracy metrics and Ljung-Box test results
        print("Model Accuracy Summary:")
        print(f"Mean Absolute Error (Purchase Value): {mae_value}")
        print(f"Mean Squared Error (Purchase Value): {mse_value}")
        print(f"Accuracy (Purchase Value): {accuracy_value:.2f}%")
        print(f"Mean Absolute Error (Purchase Volume): {mae_volume}")
        print(f"Mean Squared Error (Purchase Volume): {mse_volume}")
        print(f"Accuracy (Purchase Volume): {accuracy_volume:.2f}%")
        print(f"Mean Absolute Error (Adjusted Purchase Value): {mae_adjusted_value}")
        print(f"Mean Squared Error (Adjusted Purchase Value): {mse_adjusted_value}")
        print(f"Accuracy (Adjusted Purchase Value): {accuracy_adjusted_value:.2f}%")
        print(f"Mean Absolute Error (Adjusted Purchase Volume): {mae_adjusted_volume}")
        print(f"Mean Squared Error (Adjusted Purchase Volume): {mse_adjusted_volume}")
        print(f"Accuracy (Adjusted Purchase Volume): {accuracy_adjusted_volume:.2f}%")
    
        print("\nLjung-Box Test Results:")
        print()
        print("Original Purchase Value:")
        print(lb_value)
    
        if lb_value['lb_pvalue'][10] > 0.05:
            print("High p-value (> 0.05) → residuals are likely white noise → ✅ good model.")
        else:
            print("Low p-value (< 0.05) → residuals have structure → ❌ model may be missing something.")
    
        print()
        print("Original Purchase Volume:")
        print(lb_volume)
    
        if lb_volume['lb_pvalue'][10] > 0.05:
            print("High p-value (> 0.05) → residuals are likely white noise → ✅ good model.")
        else:
            print("Low p-value (< 0.05) → residuals have structure → ❌ model may be missing something.")
    
        print()
        print("Adjusted Purchase Value:")
        print(lb_adjusted_value)
        
        if lb_adjusted_value['lb_pvalue'][10] > 0.05:
            print("High p-value (> 0.05) → residuals are likely white noise → ✅ good model.")
        else:
            print("Low p-value (< 0.05) → residuals have structure → ❌ model may be missing something.")
    
        print()   
        print("Adjusted Purchase Volume:")
        print(lb_adjusted_volume)
    
        if lb_adjusted_volume['lb_pvalue'][10] > 0.05:
            print("High p-value (> 0.05) → residuals are likely white noise → ✅ good model.")
        else:
            print("Low p-value (< 0.05) → residuals have structure → ❌ model may be missing something.")
    
    
        # Plot comparison of original vs adjusted forecast
        plt.figure(figsize=(14, 7))
    
        plt.subplot(2, 1, 1)
        plt.plot(monthly_data['PurchaseValue'], label='Original Purchase Value')
        plt.plot(model_value.fittedvalues.astype(int), label='Fitted Purchase Value')
        plt.plot(forecast_df['ForecastPurchaseValue'], label='Forecast Purchase Value')
        plt.plot(forecast_df['AdjustedForecastPurchaseValue'], label='Adjusted Forecast Purchase Value')
        plt.legend()
        plt.title('Original vs Adjusted Forecast Purchase Value')
    
        plt.subplot(2, 1, 2)
        plt.plot(monthly_data['PurchaseVolume'], label='Original Purchase Volume')
        plt.plot(model_volume.fittedvalues.astype(int), label='Fitted Purchase Volume')
        plt.plot(forecast_df['ForecastPurchaseVolume'], label='Forecast Purchase Volume')
        plt.plot(forecast_df['AdjustedForecastPurchaseVolume'], label='Adjusted Forecast Purchase Volume')
        plt.legend()
        plt.title('Original vs Adjusted Forecast Purchase Volume')
    
        plt.tight_layout()
        plt.savefig(out_dir+f'{value}_simulation_graph.png')
        plt.show()
    
        # Outlier detection
        value_5th_percentile = monthly_data['PurchaseValue'].quantile(0.05)
        value_95th_percentile = monthly_data['PurchaseValue'].quantile(0.95)
        volume_5th_percentile = monthly_data['PurchaseVolume'].quantile(0.05)
        volume_95th_percentile = monthly_data['PurchaseVolume'].quantile(0.95)
    
        outliers_value = monthly_data[(monthly_data['PurchaseValue'] < value_5th_percentile) | (monthly_data['PurchaseValue'] > value_95th_percentile)]
        outliers_volume = monthly_data[(monthly_data['PurchaseVolume'] < volume_5th_percentile) | (monthly_data['PurchaseVolume'] > volume_95th_percentile)]
        
        # outliers_value['PurchaseValue'] = outliers_value['PurchaseValue'].apply(lambda x: f"{x:.3f}")
        # outliers_value['PurchaseVolume'] = outliers_value['PurchaseVolume'].apply(lambda x: f"{x:.3f}")


        # Outlier detection plots
        plt.figure(figsize=(14, 10))
    
        plt.subplot(2, 1, 1)
        plt.plot(monthly_data['PurchaseValue'], label='Purchase Value')
        plt.scatter(outliers_value.index, outliers_value['PurchaseValue'], color='red', label='Outliers')
        plt.axhline(value_5th_percentile, color='green', linestyle='--', label='5th Percentile')
        plt.axhline(value_95th_percentile, color='blue', linestyle='--', label='95th Percentile')
        plt.legend()
        plt.title('Outliers in Purchase Value')
    
        plt.subplot(2, 1, 2)
        plt.plot(monthly_data['PurchaseVolume'], label='Purchase Volume')
        plt.scatter(outliers_volume.index, outliers_volume['PurchaseVolume'], color='red', label='Outliers')
        plt.axhline(volume_5th_percentile, color='green', linestyle='--', label='5th Percentile')
        plt.axhline(volume_95th_percentile, color='blue', linestyle='--', label='95th Percentile')
        plt.legend()
        plt.title('Outliers in Purchase Volume')
    
        plt.tight_layout()
        plt.savefig(out_dir+f'{value}_outliers_graph.png')
        plt.show()

        outliers_value['PurchaseValue'] = outliers_value['PurchaseValue'].apply(lambda x: f"{x:.0f}")
        outliers_value['PurchaseVolume'] = outliers_value['PurchaseVolume'].apply(lambda x: f"{x:.0f}")
        
        print()
        print("outliers_value -")
        print(outliers_value[['PurchaseValue','PurchaseVolume']].to_markdown())
        print()
        print("outliers_volume -")
        print(print(outliers_value[['PurchaseValue','PurchaseVolume']].to_markdown()))
        print()
    
        forecast_df['ForecastPurchaseValue'] = forecast_df['ForecastPurchaseValue'].apply(lambda x: f"{x:.0f}")
        forecast_df['ForecastPurchaseVolume'] = forecast_df['ForecastPurchaseVolume'].apply(lambda x: f"{x:.0f}")
    
        forecast_df['AdjustedForecastPurchaseVolume'] = forecast_df['AdjustedForecastPurchaseVolume'].apply(lambda x: f"{x:.0f}")
        forecast_df['AdjustedForecastPurchaseValue'] = forecast_df['AdjustedForecastPurchaseValue'].apply(lambda x: f"{x:.0f}")

        print()
        print(f'Forecast and Simulated Data for next {forecast_period} months -')
        print()
        print(forecast_df.to_markdown())
        print()


        
        forecast_df.to_excel(out_dir+f'{value}_Price_Adj_Forecast_data.xlsx')
        
        return "Forecasting completed successfully. Results have been processed."
    
        
        #return forecast_df,outliers_value,outliers_volume
        
        # return {
        #     "forecast_df": forecast_df.to_json(orient="split"),
        #     "outliers_value": outliers_value.to_json(orient="split"),
        #     "outliers_volume": outliers_volume.to_json(orient="split")
        #         }
    
    def search_google_news(manufacturer_name):  ##, api_key, search_engine_id):
        query = f"{manufacturer_name} news"
        url = f"https://www.googleapis.com/customsearch/v1?q={query}&cx={search_engine_id}&key={api_key}"
    
        try:
            response = requests.get(url)
            response.raise_for_status()
        except requests.RequestException as e:
            print(f"Request failed: {e}")
            return
    
        articles = response.json().get("items", [])
        categorized_summary = defaultdict(list)
        sentiment_analyzer = SentimentIntensityAnalyzer()
        sentiment_counts = {"positive": 0, "neutral": 0, "negative": 0}
    
        for article in articles:
            title = article.get("title")
            link = article.get("link")
            snippet = article.get("snippet", "")
            source = article.get("displayLink", "")
    
            # Filter out common sources
            if source in ["news.google.com", "finance.yahoo.com", "reuters.com", "bbc.com", "businessinsider.com"]:
                continue
    
            # Filter by date (from Jan 2023)
            date_str = article.get("pagemap", {}).get("metatags", [{}])[0].get("article:published_time", "")
            if date_str:
                try:
                    article_date = parser.parse(date_str)
                    if article_date < datetime(2023, 1, 1):
                        continue
                except Exception:
                    pass
    
            # Limit summary to 50 words
            words = snippet.split()
            summary = " ".join(words[:50])
    
            # Sentiment analysis
            sentiment_score = sentiment_analyzer.polarity_scores(snippet)
            if sentiment_score["compound"] >= 0.05:
                sentiment = "positive"
                sentiment_counts["positive"] += 1
            elif sentiment_score["compound"] <= -0.05:
                sentiment = "negative"
                sentiment_counts["negative"] += 1
            else:
                sentiment = "neutral"
                sentiment_counts["neutral"] += 1
    
            print(f"📰 Title: {title}")
            print(f"🔗 Link: {link}")
            print(f"📝 Summary: {summary}")
            print(f"Sentiment: {sentiment.capitalize()}\n")
    
            # Categorize based on keywords
            snippet_lower = snippet.lower()
            if any(keyword in snippet_lower for keyword in ["launch", "introduce", "release", "new product"]):
                categorized_summary["Product Launches"].append(summary)
            if any(keyword in snippet_lower for keyword in ["revenue", "profit", "loss", "earnings", "financial"]):
                categorized_summary["Financial Performance"].append(summary)
            if any(keyword in snippet_lower for keyword in ["regulation", "compliance", "legal", "lawsuit"]):
                categorized_summary["Regulatory Issues"].append(summary)
            if any(keyword in snippet_lower for keyword in ["trend", "consumer", "market", "demand"]):
                categorized_summary["Market Trends"].append(summary)
            if any(keyword in snippet_lower for keyword in ["strategy", "acquisition", "investment", "decision"]):
                categorized_summary["Strategic Decisions"].append(summary)
    
        # Calculate sentiment percentages
        total_articles = sum(sentiment_counts.values())
        sentiment_percentages = {k: (v / total_articles) * 100 for k, v in sentiment_counts.items()}
    
        # Print sentiment summary
        print("\n📊 Sentiment Summary:")
        for sentiment, percentage in sentiment_percentages.items():
            print(f"{sentiment.capitalize()}: {percentage:.2f}%")
    
        # Print categorized summary
        print("\n📊 Overall Summary:")
        for category, summaries in categorized_summary.items():
            print(f"\n🔹 {category}:")
            for s in summaries:
                print(f"- {s}")
    
    
    tool = {
        "name": "forecast_with_price_elasticity",
        "description": "Forecasts future purchase value and volume based on historical data, adjusted for price changes and price elasticity. Also evaluates model accuracy and detects outliers.",
        "parameters": {
                "type": "object",
                "properties": {
                    "df": {
                        "type": "object",
                        "description": "A pandas DataFrame with 'DateKey', 'PurchaseValue', and 'PurchaseVolume'."
                    },
                    "price_adjustment": {
                        "type": "number",
                        "description": "Percentage change in price (e.g., 10 for +10%)."
                    },
                    "price_elasticity": {
                        "type": "number",
                        "description": "Price elasticity of demand (e.g., -1.5)."
                    },
                    "forecast_months": {
                        "type": "integer",
                        "description": "Number of months to forecast."
                    }
                },
            "required": ["df", "price_adjustment", "price_elasticity", "forecast_months"]
        }
    }

    news_tool = {
                  "name": "search_google_news",
                  "description": "Searches Google News for recent articles about a manufacturer, filters out common sources, and summarizes the results.",
                  "parameters": {
                    "type": "object",
                    "properties": {
                      "manufacturer_name": {
                        "type": "string",
                        "description": "The name of the manufacturer to search news for."
                      }
                    },
                    "required": ["manufacturer_name"]
                  }
                }

    
    
    # from autogen.agentchat.contrib.agent_utils import function_to_openai_tool
    config_list = autogen.config_list_from_json(env_or_file="config.json")
    
    
    # Config for agents that need to call functions
    llm_config_with_functions = {
        "functions": [tool,news_tool],
        "config_list": config_list,
        "timeout": 120,
    }
    
    # Config for GroupChatManager (no functions allowed)
    llm_config_no_functions = {
        "config_list": config_list,
        "timeout": 120,
    }
    
    
    # Disable Docker for code execution
    code_execution_config = {
        "use_docker": False
    }
    
    # Create assistant agent
    assistant = AssistantAgent(
        name="assistant",
        llm_config=llm_config_no_functions,
        code_execution_config=code_execution_config
    )
    
    # Create user proxy agent
    user_proxy = UserProxyAgent(
        name="user_proxy",
        human_input_mode="NEVER",
        default_auto_reply='.....',
        max_consecutive_auto_reply=5,
        is_termination_msg=lambda x: x.get("content", "").rstrip().endswith("TERMINATE"),
        code_execution_config={"work_dir": "web"},
        system_message="""Reply TERMINATE if the task has been solved at full satisfaction.
    Otherwise, reply CONTINUE, or the reason why the task is not solved yet."""
    )
    
    
    # Register it
    user_proxy.register_function(tool)
    user_proxy.register_for_execution(name="forecast_with_price_elasticity",
                                      description="Forecasts purchase data with price elasticity adjustments.")(forecast_with_price_elasticity)

    user_proxy.register_function(news_tool)
    user_proxy.register_for_execution(name="search_google_news",
                                      description="Searches Google News for recent articles about a manufacturer, filters out common sources, and summarizes the results.")(search_google_news)
    
    def forecast_with_price_elasticity_wrapper(price_adjustment, price_elasticity, forecast_months):
        return forecast_with_price_elasticity(
            df=df_agg,
            price_adjustment=price_adjustment,
            price_elasticity=price_elasticity,
            forecast_months=forecast_months)
    
    
    user_proxy.register_function(function_map={"forecast_with_price_elasticity": forecast_with_price_elasticity_wrapper})
    # tool = {
    #     "name": "forecast_with_price_elasticity",
    #     "description": "Provides forecasting and what-if analysis for price changes.",
    #     "parameters": {
    #         "type": "object",
    #         "properties": {
    #             "df": {"type": "string", "description": "Serialized DataFrame (e.g., CSV or JSON string)"},
    #             "price_adjustment": {"type": "number"},
    #             "price_elasticity": {"type": "number"},
    #             "forecast_months": {"type": "integer"}
    #         },
    #             "required": ["df", "price_adjustment", "price_elasticity", "forecast_months"]
    #     }
    # }
    
    
    
    
    # Agent 1: Data Analysis & Exploration
    agent_1 = AssistantAgent(
        name="DataAnalyst",
        llm_config=llm_config_with_functions,
        max_consecutive_auto_reply=5,
        code_execution_config=code_execution_config,
        system_message=rf"""
        Here is a table of purchase values and volume for given dates: {df_agg_check} for {value} manufacturer
        
        You are responsible for performing descriptive statistics and exploratory data analysis (EDA) on the provided manufacturer dataset.
        Your tasks include to Provide detail insights on::
        - Summarizing key statistics (mean, median, std, etc.)
        - Identifying trends, patterns, and anomalies
        Reply TERMINATE when task is done
        """
    )
    
    # Agent 2: Forecasting with Price Elasticity
    agent_2 = AssistantAgent(
        name="Forecaster",
        llm_config=llm_config_with_functions,
        code_execution_config=code_execution_config,
        system_message=rf"""
            Here is a table of purchase values and volume for given dates:
            
            {df_agg_check}
            
            Please apply the `forecast_with_price_elasticity` function with the following parameters:
            - df = {df_agg}
            - price_adjustment = {price_adjustment}
            - price_elasticity = -0.5
            - forecast_months = {forecast_months}
            
            Provide detail insights on:
            - Model accuracy
            - Outliers and its handling in case of manufacturer's performance
            - Simulation results with price adjustment
            - Price adjustment applied and its impact on the market
            - Actionable recommendations for the manufacturer to improve market performance.
            - Any new patterns in data
            Reply TERMINATE when task is done
        """
    )
    
    
    #agent_2.register_for_llm(name="forecast_with_price_elasticity",description="Forcasts the data for given manufacturer value using forecast_with_price_elasticity function")(forecast_with_price_elasticity)
    # user_proxy.register_for_execution(name="forecast_with_price_elasticity",description="Forcasts the data for given manufacturer value using forecast_with_price_elasticity function")(forecast_with_price_elasticity)
    
    
    agent_3 = AssistantAgent(
        name="MarketResearcher",
        llm_config=llm_config_with_functions,  # No function calling needed
        code_execution_config=code_execution_config,
        system_message=f"""
    You are a market research analyst. Your task is to gather recent news articles and updates about a specific {value} from January 2023 to the present.
    
    Please apply the `search_google_news` function with the following parameters:
    - manufacturer_name = {value}

    Focus on:
    - Product launches
    - Financial performance
    - Regulatory issues
    - Market trends
    - Strategic decisions
    
    Summarize the findings clearly and concisely on the results of `search_google_news` function,also give information on the market sentiment. 
    Include publication dates and source names. If no relevant news is found, state that explicitly.
    
    Reply TERMINATE when task is done
    """
    )
    
    # #Agent 4: Strategic Recommendations
    # agent_4 = AssistantAgent(
    #     name="StrategyAdvisor",
    #     llm_config=llm_config_no_functions,
    #     code_execution_config=code_execution_config,
    #     system_message=rf"""
    #     Be stratergy Advisor for {value} manufacturer
    #     You integrate insights from DataAnalyst, Forecaster, and MarketResearcher to develop strategic recommendations.
    #     Your recommendations must be:
    #     - Actionable
    #     - Measurable
    #     - Goal-specific
    #     Base your suggestions on data-driven insights, forecasting simulations, and external market conditions
    
    #     """
    # )
    
    
    # Group Chat Setup
    group_chat = GroupChat(
        agents=[user_proxy, 
                agent_1,
                agent_2,
                agent_3], #agent_4],
        messages=[],
        max_round=5
    )
    
    # Group Chat Manager
    manager = GroupChatManager(groupchat=group_chat,llm_config=llm_config_no_functions)
    
    # Start the conversation by sending a message from the user
    #user_proxy.register_function(function_map={"forecast_with_price_elasticity": forecast_with_price_elasticity})
    
    
    
    user_message = f"""
    
    Here is a table of purchase values and volume for given dates: 
    
    {df_agg_check}
    
    Show some descriptive statistics of the given data for the manufacturer
    
    Please apply `forecast_with_price_elasticity` function with the following parameters:
    - df= data provided as above
    - price_adjustment = {price_adjustment}
    - price_elasticity = -0.5
    - forecast_months = {forecast_months}
    
    Make sure to include all parameters, including the DataFrame, in the function call.
    
    After forcasting provide detail insights on:
    - Model accuracy
    - Outliers and its handling in case of {value} manufacturer's performance
    - Simulation results with price adjustment
    - Price adjustment applied and its impact on the market
    - Any new patterns in data
    
    Find news about {value} from January 2023 upto now 
        
    Please apply the `search_google_news` function with the following parameters:
    - manufacturer_name = {value}

    And provide information and with reference website links mentioned in output

    Summarize the findings clearly and concisely on the results of `search_google_news` function also give information on the market sentiment.
    Include publication dates and source names
    and suggest actionable recommendations for the manufacturer to improve market performance.

    """
    #Please analyze the uploaded manufacturer {value} dataset and provide strategic recommendations.
    # Start the conversation
    # user_proxy.initiate_chat(manager, message=user_message,max_turns=3)
    
    
    # user_proxy.initiate_chat(manager,message=user_message,max_turns=5,
    #                          function_call_kwargs={
    #                                                 "forecast_with_price_elasticity": {
    #                                                     "df": df_agg,
    #                                                     "price_adjustment": {price_adjustment},
    #                                                     "price_elasticity": -0.5,
    #                                                     "forecast_months": {forecast_months}
    #                                                 }
    #                                             }
    # )

    user_proxy.initiate_chat(
    manager,
    message=user_message,
    max_turns=5,
    function_call_kwargs={
                            "forecast_with_price_elasticity": {
                                "df": df_agg,
                                "price_adjustment": price_adjustment,
                                "price_elasticity": -0.5,
                                "forecast_months": forecast_months},
                            "search_google_news": {"manufacturer_name": value}})

    print()
    end_time = time.time()
    
    execution_time = int(end_time - start_time)
    formatted_time = str(timedelta(seconds=execution_time))
    print(f"Execution time HH:MM:SS - {formatted_time}")
    print()
    start = input('check for other manufacturer value : Type - (Y/N)')
    start = start.upper()
    if start == 'N':
        print()
        print(f'Execution completed for {value}')
        break
    # else:
    #     print('Type only - (Y/N) !')
print()
print('--------------------------------------------------------------------------------')
print('########## Execution TERMINATED ##########')