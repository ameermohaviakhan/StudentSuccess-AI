from flask import Flask, render_template, request, send_file
import joblib
import os
import pandas as pd
import math
import io
import uuid

app = Flask(__name__)

# Maximum uploaded file size: 10 MB
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Temporary storage for bulk prediction results
bulk_downloads = {}

# Load trained Machine Learning model
model_path = os.path.join(app.root_path, "student_success_model.pkl")
final_model = joblib.load(model_path)

print("Machine Learning model loaded successfully!")


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():
    return render_template("index.html")


# ==========================================
# INDIVIDUAL PREDICTION PAGE
# ==========================================

@app.route("/prediction")
def prediction():
    return render_template("prediction.html")


def show_error(message, form_data):
    return render_template(
        "prediction.html",
        error=message,
        form_data=form_data
    )


# ==========================================
# INDIVIDUAL STUDENT PREDICTION
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    form_data = request.form

    try:
        attendance = float(form_data["attendance"])
        study_hours = float(form_data["study_hours"])

        quiz_marks = [
            float(form_data[f"quiz{i}"])
            for i in range(1, 5)
        ]

        assignment_marks = [
            float(form_data[f"assignment{i}"])
            for i in range(1, 5)
        ]

        midterm = float(form_data["midterm"])

    except (ValueError, KeyError):
        return show_error(
            "Please enter valid numerical values in all fields.",
            form_data
        )

    all_values = (
        [attendance, study_hours, midterm]
        + quiz_marks
        + assignment_marks
    )

    if not all(math.isfinite(value) for value in all_values):
        return show_error(
            "Please enter valid numerical values.",
            form_data
        )

    if not 0 <= attendance <= 100:
        return show_error(
            "Attendance must be between 0 and 100.",
            form_data
        )

    if not 0 <= study_hours <= 24:
        return show_error(
            "Study hours must be between 0 and 24.",
            form_data
        )

    if not all(0 <= mark <= 3.75 for mark in quiz_marks):
        return show_error(
            "Each quiz mark must be between 0 and 3.75.",
            form_data
        )

    if not all(0 <= mark <= 2.5 for mark in assignment_marks):
        return show_error(
            "Each assignment mark must be between 0 and 2.5.",
            form_data
        )

    if not 0 <= midterm <= 25:
        return show_error(
            "Midterm marks must be between 0 and 25.",
            form_data
        )

    # Calculate combined marks
    quiz_total = sum(quiz_marks)
    assignment_total = sum(assignment_marks)

    # Prepare model input
    input_data = pd.DataFrame([{
        "Attendance (%)": attendance,
        "Assignment Score (out of 10)": assignment_total,
        "Daily Study Hours": study_hours,
        "Total Quiz Marks (out of 15)": quiz_total,
        "Total Midterm Marks (out of 25)": midterm
    }])

    # Predict final examination marks
    prediction_result = float(
        final_model.predict(input_data)[0]
    )

    # Categorize prediction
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

    progress_value = max(
        0,
        min(100, prediction_result)
    )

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


# ==========================================
# BULK PREDICTION PAGE
# ==========================================

@app.route("/bulk-prediction")
def bulk_prediction():
    return render_template("bulk_prediction.html")


# ==========================================
# DOWNLOAD SAMPLE TEMPLATE
# ==========================================

@app.route("/download-template/<file_format>")
def download_template(file_format):

    columns = [
        "Student_ID",
        "Attendance",
        "Study_Hours",
        "Quiz1",
        "Quiz2",
        "Quiz3",
        "Quiz4",
        "Assignment1",
        "Assignment2",
        "Assignment3",
        "Assignment4",
        "Midterm"
    ]

    sample_data = pd.DataFrame(columns=columns)

    if file_format == "csv":

        output = io.StringIO()
        sample_data.to_csv(output, index=False)

        return send_file(
            io.BytesIO(output.getvalue().encode("utf-8")),
            as_attachment=True,
            download_name="Student_Template.csv",
            mimetype="text/csv"
        )

    elif file_format == "xlsx":

        output = io.BytesIO()

        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            sample_data.to_excel(writer, index=False)

        output.seek(0)

        return send_file(
            output,
            as_attachment=True,
            download_name="Student_Template.xlsx",
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    else:
        return "Invalid file format!", 400


# ==========================================
# BULK STUDENT PREDICTION
# ==========================================

@app.route("/bulk-predict", methods=["POST"])
def bulk_predict():

    if "student_file" not in request.files:
        return "No file uploaded!", 400

    file = request.files["student_file"]

    if file.filename == "":
        return "Please select a file!", 400

    try:

        # Read CSV or Excel file
        filename = file.filename.lower()

        if filename.endswith(".csv"):
            df = pd.read_csv(file)

        elif filename.endswith(".xlsx"):
            df = pd.read_excel(file, engine="openpyxl")

        else:
            return "Unsupported file format! Upload CSV or XLSX.", 400

        # Check empty dataset
        if df.empty:
            return "The uploaded file contains no student records!", 400

        # Maximum student limit
        if len(df) > 5000:
            return "Maximum upload limit is 5000 students!", 400

        # Required columns
        required_columns = [
            "Student_ID",
            "Attendance",
            "Study_Hours",
            "Quiz1",
            "Quiz2",
            "Quiz3",
            "Quiz4",
            "Assignment1",
            "Assignment2",
            "Assignment3",
            "Assignment4",
            "Midterm"
        ]

        # Check missing columns
        missing_columns = [
            column for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:
            return (
                "Missing columns: " + ", ".join(missing_columns)
            ), 400

        # Check student IDs
        if df["Student_ID"].isnull().any():
            return "Some students have missing IDs!", 400

        if df["Student_ID"].astype(str).str.strip().eq("").any():
            return "Student IDs cannot be empty!", 400

        # Convert numerical columns
        numeric_columns = required_columns[1:]

        for column in numeric_columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

        # Check missing or invalid numerical values
        if df[numeric_columns].isnull().any().any():
            return (
                "Some numerical values are missing or invalid. "
                "Please check your uploaded file."
            ), 400

        # Check infinite values
        if not all(
            math.isfinite(value)
            for value in df[numeric_columns].to_numpy().flatten()
        ):
            return "Your file contains invalid numerical values!", 400

        # Validate attendance
        if not df["Attendance"].between(0, 100).all():
            return "Attendance must be between 0 and 100!", 400

        # Validate study hours
        if not df["Study_Hours"].between(0, 24).all():
            return "Study hours must be between 0 and 24!", 400

        # Validate quiz marks
        quiz_columns = [
            "Quiz1",
            "Quiz2",
            "Quiz3",
            "Quiz4"
        ]

        if not df[quiz_columns].apply(
            lambda column: column.between(0, 3.75).all()
        ).all():

            return "Each quiz mark must be between 0 and 3.75!", 400

        # Validate assignment marks
        assignment_columns = [
            "Assignment1",
            "Assignment2",
            "Assignment3",
            "Assignment4"
        ]

        if not df[assignment_columns].apply(
            lambda column: column.between(0, 2.5).all()
        ).all():

            return "Each assignment mark must be between 0 and 2.5!", 400

        # Validate midterm
        if not df["Midterm"].between(0, 25).all():
            return "Midterm marks must be between 0 and 25!", 400

        # Calculate total quiz marks
        df["Quiz_Total"] = df[quiz_columns].sum(axis=1)

        # Calculate total assignment marks
        df["Assignment_Total"] = df[assignment_columns].sum(axis=1)

        # Prepare input for Machine Learning model
        input_data = pd.DataFrame({

            "Attendance (%)": df["Attendance"],

            "Assignment Score (out of 10)": df["Assignment_Total"],

            "Daily Study Hours": df["Study_Hours"],

            "Total Quiz Marks (out of 15)": df["Quiz_Total"],

            "Total Midterm Marks (out of 25)": df["Midterm"]

        })

        # Generate predictions for all students
        predictions = final_model.predict(input_data)

        # Add predictions to dataset
        df["Predicted_Final_Marks"] = predictions.round(2)

        # Generate unique download ID
        download_id = str(uuid.uuid4())

        # Store results temporarily
        bulk_downloads[download_id] = df.copy()

        # Keep only the latest 20 result sets
        if len(bulk_downloads) > 20:
            oldest_id = next(iter(bulk_downloads))
            del bulk_downloads[oldest_id]

        # Prepare results for webpage
        results = df[
            [
                "Student_ID",
                "Attendance",
                "Study_Hours",
                "Quiz_Total",
                "Assignment_Total",
                "Midterm",
                "Predicted_Final_Marks"
            ]
        ].to_dict(orient="records")

        # Display results
        return render_template(
            "bulk_result.html",
            results=results,
            download_id=download_id
        )

    except Exception:
        return (
            "Something went wrong while processing your file. "
            "Please check the file format and contents."
        ), 400


# ==========================================
# DOWNLOAD BULK PREDICTION RESULTS
# ==========================================

@app.route("/download-bulk-results/<download_id>/<file_format>")
def download_bulk_results(download_id, file_format):

    # Check whether results exist
    if download_id not in bulk_downloads:
        return "Prediction results not found or expired!", 404

    df = bulk_downloads[download_id].copy()

    # Select useful output columns
    output_columns = [
        "Student_ID",
        "Attendance",
        "Study_Hours",
        "Quiz1",
        "Quiz2",
        "Quiz3",
        "Quiz4",
        "Quiz_Total",
        "Assignment1",
        "Assignment2",
        "Assignment3",
        "Assignment4",
        "Assignment_Total",
        "Midterm",
        "Predicted_Final_Marks"
    ]

    output_df = df[output_columns]

    # Download CSV
    if file_format == "csv":

        output = io.StringIO()

        output_df.to_csv(output, index=False)

        return send_file(
            io.BytesIO(output.getvalue().encode("utf-8")),
            as_attachment=True,
            download_name="Student_Prediction_Results.csv",
            mimetype="text/csv"
        )

    # Download Excel
    elif file_format == "xlsx":

        output = io.BytesIO()

        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            output_df.to_excel(
                writer,
                index=False
            )

        output.seek(0)

        return send_file(
            output,
            as_attachment=True,
            download_name="Student_Prediction_Results.xlsx",
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    else:
        return "Invalid file format!", 400


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":
    app.run(debug=False)