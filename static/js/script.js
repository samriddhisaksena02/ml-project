/**
 * Diabetes Prediction System - Client-side Utilities
 * Second-Year B.Tech Academic Project
 */

document.addEventListener("DOMContentLoaded", function () {
  // 1. Initialize Bootstrap Tooltips if available
  const tooltipTriggerList = [].slice.call(
    document.querySelectorAll('[data-bs-toggle="tooltip"]')
  );
  tooltipTriggerList.map(function (tooltipTriggerEl) {
    return new bootstrap.Tooltip(tooltipTriggerEl);
  });

  // 2. Sample Data Loaders (For easy Viva Demonstration)
  const btnSampleLow = document.getElementById("btn-sample-low");
  const btnSampleHigh = document.getElementById("btn-sample-high");
  const form = document.getElementById("prediction-form");
  const submitBtn = document.getElementById("btn-predict");
  const submitSpinner = document.getElementById("predict-spinner");
  const submitText = document.getElementById("predict-text");

  // Representative Low-Risk (Non-Diabetic) sample values
  const sampleLowRisk = {
    Pregnancies: 1,
    Glucose: 85,
    BloodPressure: 66,
    SkinThickness: 29,
    Insulin: 90,
    BMI: 24.2,
    DiabetesPedigreeFunction: 0.25,
    Age: 25
  };

  // Representative High-Risk (Diabetic) sample values
  const sampleHighRisk = {
    Pregnancies: 6,
    Glucose: 175,
    BloodPressure: 88,
    SkinThickness: 34,
    Insulin: 220,
    BMI: 36.5,
    DiabetesPedigreeFunction: 0.78,
    Age: 51
  };

  function fillForm(data) {
    for (const [key, value] of Object.entries(data)) {
      const input = document.getElementById(key);
      if (input) {
        input.value = value;
        input.classList.remove("is-invalid");
        input.classList.add("is-valid");
      }
    }
  }

  if (btnSampleLow) {
    btnSampleLow.addEventListener("click", function () {
      fillForm(sampleLowRisk);
    });
  }

  if (btnSampleHigh) {
    btnSampleHigh.addEventListener("click", function () {
      fillForm(sampleHighRisk);
    });
  }

  // 3. Form submission handling with loading indicator
  if (form) {
    form.addEventListener("submit", function (e) {
      if (!form.checkValidity()) {
        e.preventDefault();
        e.stopPropagation();
        form.classList.add("was-validated");
        return;
      }

      // Show spinner during inference
      if (submitBtn && submitSpinner && submitText) {
        submitBtn.disabled = true;
        submitSpinner.classList.remove("d-none");
        submitText.textContent = "Analyzing Measurements...";
      }
    });

    // Reset button handler
    const btnReset = document.getElementById("btn-reset");
    if (btnReset) {
      btnReset.addEventListener("click", function () {
        form.reset();
        form.classList.remove("was-validated");
        const inputs = form.querySelectorAll(".form-control");
        inputs.forEach(input => {
          input.classList.remove("is-valid", "is-invalid");
        });
      });
    }
  }
});
