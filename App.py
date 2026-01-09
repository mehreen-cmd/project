!pip install scikit-surprise joblib


# Step 1: Imports
import joblib
from surprise import Dataset, KNNBasic, accuracy
from surprise.model_selection import train_test_split
from google.colab import files

# Step 2: Load Dataset (MovieLens 100K built-in)
data = Dataset.load_builtin('ml-100k')  # Directly from library

# Step 3: Split Dataset (Train/Test)
trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

# Step 4: Define KNN Model (Item-based Collaborative Filtering)
sim_options = {
    'name': 'cosine',
    'user_based': False  # Item-based filtering
}

model = KNNBasic(sim_options=sim_options)

# Step 5: Train the Model
model.fit(trainset)

# Step 6: Evaluate Model (RMSE)
predictions = model.test(testset)
accuracy.rmse(predictions)  # Print RMSE

# Step 7: Save Model (joblib)
joblib.dump(model, 'movie_knn_model.pkl')
print("✅ Model saved successfully!")

# Step 8: Optional Download
download_model = False  # Change to True if you want to download
if download_model:
    from google.colab import files
    files.download('movie_knn_model.pkl')


# Step 8: Download Model
files.download('movie_knn_model.pkl')

# Step 9: Quick Prediction Example
# Example: Predict rating for User 196 and Movie 302
user_id = '196'
movie_id = '302'

prediction = model.predict(user_id, movie_id)
print(f"Predicted rating for User {user_id} and Movie {movie_id}: {round(prediction.est, 2)}")
