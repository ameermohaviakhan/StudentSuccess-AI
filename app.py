from flask import Flask, render_template, request
import joblib
import os
import pandas as pd
import math

app = Flask(__name__)

# Load trained Machine Learning model
model_path = os.path.join(app.root_path, "student_success_model.pkl")
final_model = joblib.load(model_path)

print("Machine Learning model loaded successfully!")


# Home Page
@app.route("/")
def home():
    return render_template("index.html")


# Prediction Page
@app.route("/prediction")
def prediction():
    return render_template("prediction.html")


# Display Validation Errors
def show_error(message, form_data):
    return render_template(
        "prediction.html",
        error=message,
        form_data=form_data
    )


# Prediction Processing
@app.route("/predict", methods=["POST"])
def predict():

    form_data = request.form

    try:
        # Academic Information
        attendance = float(form_data["attendance"])
        study_hours = float(form_data["study_hours"])

        # Quiz Marks
        quiz_marks = [
            float(form_data[f"quiz{i}"])
            for i in range(1, 5)
        ]

        # Assignment Marks
        assignment_marks = [
            float(form_data[f"assignment{i}"])
            for i in range(1, 5)
        ]

        # Midterm Marks
        midterm = float(form_data["midterm"])

    except (ValueError, KeyError):
        return show_error(
            "Please enter valid numerical values in all fields.",
            form_data
        )

    # Check for invalid numerical values
    all_values = [
        attendance,
        study_hours,
        midterm
    ] + quiz_marks + assignment_marks

    if not all(math.isfinite(value) for value in all_values):
        return show_error(
            "Please enter valid numerical values.",
            form_data
        )

    # Validate Attendance
    if not 0 <= attendance <= 100:
        return show_error(
            "Attendance must be between 0 and 100.",
            form_data
        )

    # Validate Study Hours
    if not 0 <= study_hours <= 24:
        return show_error(
            "Study hours must be between 0 and 24.",
            form_data
        )

    # Validate Quiz Marks
    if not all(0 <= mark <= 3.75 for mark in quiz_marks):
        return show_error(
            "Each quiz mark must be between 0 and 3.75.",
            form_data
        )

    # Validate Assignment Marks
    if not all(0 <= mark <= 2.5 for mark in assignment_marks):
        return show_error(
            "Each assignment mark must be between 0 and 2.5.",
            form_data
        )

    # Validate Midterm Marks
    if not 0 <= midterm <= 25:
        return show_error(
            "Midterm marks must be between 0 and 25.",
            form_data
        )

    # Calculate Total Marks
    quiz_total = sum(quiz_marks)
    assignment_total = sum(assignment_marks)

    # Prepare Input for ML Model
    input_data = pd.DataFrame([{
        "Attendance (%)": attendance,
        "Assignment Score (out of 10)": assignment_total,
        "Daily Study Hours": study_hours,
        "Total Quiz Marks (out of 15)": quiz_total,
        "Total Midterm Marks (out of 25)": midterm
    }])

    # Generate Prediction
    prediction_result = float(final_model.predict(input_data)[0])

    # Determine Performance Category
    if prediction_result >= 85:
        category = "Excellent"
        category_color = "excellent"

    elif prediction_result >= 70:
        category = "Good"
        category_color = "good"

    elif prediction_result >= 50:
        category = "Average"
        category_color = "average"

    else:
        category = "Needs Improvement"
        category_color = "needs-improvement"

    # Prepare Progress Bar Value
    progress_value = max(0, min(100, prediction_result))

    # Display Result
    return render_template(
        "result.html",
        prediction=round(prediction_result, 2),
        category=category,
        category_color=category_color,
        progress_value=progress_value,
        attendance=attendance,
        study_hours=study_hours,
        quiz_total=round(quiz_total, 2),
        assignment_total=round(assignment_total, 2),
        midterm=midterm
    )


# Run Flask Application
if __name__ == "__main__":
    app.run(debug=False)