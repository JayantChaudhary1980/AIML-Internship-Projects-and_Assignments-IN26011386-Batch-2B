"""
Movie Recommendation System
Flask web app
"""

from flask import Flask, render_template, request
from Movie_Recommendation_System.recommender import get_recommendations

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    recommendations = []
    similar_users   = []
    user_id         = None
    error           = None

    if request.method == "POST":
        try:
            user_id = int(request.form["user_id"])
            recommendations, similar_users = get_recommendations(user_id, top_n=5)
            if isinstance(similar_users, str):
                error = similar_users
                similar_users = []
        except ValueError:
            error = "Please enter a valid numeric User ID."

    return render_template(
        "index.html",
        recommendations=recommendations,
        similar_users=similar_users,
        user_id=user_id,
        error=error,
    )

if __name__ == "__main__":
    app.run(debug=True)
