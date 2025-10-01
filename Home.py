import streamlit as st
import pandas as pd
import datetime
import joblib
from sklearn.preprocessing import StandardScaler
import numpy as np

#load modelnya
model = joblib.load("linear_regression.pkl")
pt = joblib.load("power_transfromer.pkl")
scaler = joblib.load("scaler.pkl")

# Set page config
st.set_page_config(
    page_title="Good Health and Wellbeing Prediction App",
    page_icon="❤️‍🩹",
    layout="wide",
)

# Landing Page
st.title("Welcome to the Good Health & Well-Being Prediction App ❤️")
st.caption("Empower yourself with knowledge about your health status. 🚀")
st.divider()

st.subheader("Please fill in the details below to get started:")
st.caption("We only use this information to provide personalized insights.")

# User Input
name = st.text_input("**Enter your name**", placeholder="Ex. John Doe", max_chars=50)

age = st.number_input(
    "**Enter your age**",
    placeholder=25,
    step=1,
    help="*(Age in years)*",
)
st.write("You entered", age, "years")
#clasification age
if age < 0 or age > 80:
    classification_age = "Invalid age"
elif age <= 20:
    classification_age = "Less than 20"
elif age <= 35:
    classification_age = "21 to 35"
elif age <= 50:
    classification_age = "36 to 50"
else:  # age between 51 and 80
    classification_age = "51 or more"
# Mapping age
age_mapping = {
    "36 to 50": 2,
    "51 or more": 3,
    "21 to 35": 1,
    "Less than 20": 0,
}
st.write("Classified age:", classification_age)
if classification_age in age_mapping:
    st.write("Mapped Age Level:", age_mapping[classification_age])
else:
    st.write("Invalid age entered.")

#nanti ubah aja ini nya
gender_mapping = {
    "Male": "Male",
    "Female": "Female",
    "Other": "Nan",
}
gender_numeric = {
    "Male": 0,
    "Female": 1,
    "Other": 2
}

gender = st.radio(
    "**Select your gender *(select one)***",
    ["Male", "Female", "Other"]
)
st.write("You selected", gender)

# Make 2 columns
col1, col2 = st.columns(2)
with col1:
    fruitVeggies_mapping = {
        "never (0 servings)": 0,
        "Almost never (1 servings)": 1,
        "Rarely (2 serving)": 2,
        "Occasionally (3 servings)": 3,
        "Often (4 servings)": 4,
        "Very often (5 or more servings)": 5
    }
    fruitVeggies = st.radio(
    "**1. How Many Fruits Or Vegetables Do You Eat Everyday?**",
        [
            "never (0 servings)",
            "Almost never (1 servings)",
            "Rarely (2 serving)",
            "Occasionally (3 servings)",
            "Often (4 servings)",
            "Very often (5 or more servings)"
        ]
    )
    st.write("You selected ", fruitVeggies)
    st.write("Mapped Fruit and Veggies Level:", fruitVeggies_mapping[fruitVeggies])

    stress_mapping = {
    "Not at all stressful": 0,
    "Slightly stressful": 1,
    "Somewhat stressful": 2,
    "Moderately stressful": 3,
    "Very stressful": 4,
    "Extremely stressful": 5
    }
    dailyStress = st.radio(
        "**2. How Much Stress Do You Typically Experience Everyday?**",
        [
            "Not at all stressful",
            "Slightly stressful",
            "Somewhat stressful",
            "Moderately stressful",
            "Very stressful",
            "Extremely stressful"
        ]
    )
    st.write("You selected ", dailyStress)
    st.write("Mapped Stress Level:", stress_mapping[dailyStress])

    placesVisited_mapping = {
        "never" : 0,
        "1": 1,
        "2": 2,
        "3": 3,
        "4": 4,
        "5": 5,
        "6": 6,
        "7": 7,
        "8": 8,
        "9": 9,
        "More than 10": 10
    }
    placesVisited = st.select_slider(
        "**3. How Many New Places Do You Visit In a Month?**",
        options=[
            "never",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "More than 10",
        ]
    )
    st.write("selected", placesVisited)
    st.write("Mapped Places Visited Level:", placesVisited_mapping[placesVisited])

    coreCircle_mapping = {
        "No one": 0,
        "1": 1,
        "2": 2,
        "3": 3,
        "4": 4,
        "5": 5,
        "6": 6,
        "7": 7,
        "8": 8,
        "9": 9,
        "Large close circle": 10
    }
    coreCircle= st.select_slider(
        "**4. How Many People That Are Very Close To You?**",
        options=[
            "No one",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "Large close circle",
        ]
    )
    st.write("selected", coreCircle)
    st.write("Mapped Core Circle Level:", coreCircle_mapping[coreCircle])

    supportingOthers_mapping = {
        "never" : 0,
        "1": 1,
        "2": 2,
        "3": 3,
        "4": 4,
        "5": 5,
        "6": 6,
        "7": 7,
        "8": 8,
        "9": 9,
        "Many people (more than 10)": 10
    }
    supportingOthers = st.select_slider(
        "**5. How Many People Do You Help to Achieve a Better Life??**",
        options=[
            "never",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "Many people (more than 10) ",
        ]
    )
    st.write("selected", supportingOthers)
    st.write("Mapped Supporting Others Level:", supportingOthers_mapping[supportingOthers])

    socialNetwork_mapping = {
        "No interactions at all" :0,
        "1": 1,
        "2": 2,
        "3": 3,
        "4": 4,
        "5": 5,
        "6": 6,
        "7": 7,
        "8": 8,
        "9": 9,
        "A Lot of interactions": 10
    }
    socialNetwork = st.select_slider(
        "**6. With How Many People do You Interact With During the Day?**",
        options=[
            "No interactions at all",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "A Lot of interactions",
        ]
    )
    st.write("selected", socialNetwork)
    st.write("Mapped Supporting Others Level:", socialNetwork_mapping[socialNetwork])
    
    achievements_mapping = {
        "No achievements" :0,
        "1": 1,
        "2": 2,
        "3": 3,
        "4": 4,
        "5": 5,
        "6": 6,
        "7": 7,
        "8": 8,
        "9": 9,
        "Many achievements (more than 10)": 10
    }
    achievements = st.select_slider(
        "**7. How Many Remarkable Achievements Are You Proud of?**",
        options=[
            "No achievements",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "Many achievements (more than 10)",
        ]
    )
    st.write("selected", achievements)
    st.write("Mapped Achievements Level:", achievements_mapping[achievements])

    donations_mapping = {
        "Never" :0,
        "Almost never": 1,
        "Rarely": 2,
        "Often": 3,
        "Very often": 4,
        "Always": 5,
    }
    donation =st.radio(
        "**8. How Many Times do You Donate Your Time or Money for a Good Causes?**",
        [
            "Never",
            "Almost never",
            "Rarely",
            "Often",
            "Very often",
            "Always",
        ]
    )
    st.write("selected", donation)
    st.write("Mapped Donations Level:", donations_mapping[donation])

    bmiRange_mapping = {
        "Underweight to  normal weight ( Less than 18.5 untill 24.9)": 1,
        "Overweight to Obesity (25 until 29.9 or more)": 2,
    }
    bmiRange = st.radio(
        "**9. What  Is Your Body Mass Index (BMI) Range?**",
        [
            "Underweight to  normal weight ( Less than 18.5 untill 24.9)",
            "Overweight to Obesity (25 until 29.9 or more)",
        ]
    )
    st.write("selected", bmiRange)
    st.write("Mapped BMI Range Level:", bmiRange_mapping[bmiRange])

with col2:
    toDoCompletition_mapping = {
        "never" :0,
        "1": 1,
        "2": 2,
        "3": 3,
        "4": 4,
        "5": 5,
        "6": 6,
        "7": 7,
        "8": 8,
        "9": 9,
        "Always (10)": 10
    }
    toDoCompletition = st.select_slider(
        "**10. Rate How Well Do You Complete Your Weekly To-Do Lists?**",
        options=[
            "never",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "Always (10)",
        ]
    )
    st.write("selected", toDoCompletition)
    st.write("Mapped To Do Completition Level:", toDoCompletition_mapping[toDoCompletition])

    flow_mapping = {
        "never" :0,
        "1": 1,
        "2": 2,
        "3": 3,
        "4": 4,
        "5": 5,
        "6": 6,
        "7": 7,
        "8": 8,
        "9": 9,
        "More than 10": 10
    }
    flow = st.select_slider(
        "**11. In a typical day, how many hours do you experience ‘flow’?**",
        help="*(Flow is a state of total immersion in an activity—often called being “in the zone.)*",
        options=[
            "never",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "More than 10",
        ]
    )
    st.write("selected", flow)
    st.write("Mapped Flow Level:", flow_mapping[flow])

    steps_mapping = {
        "None": 0,
        "1": 1,
        "2": 2,
        "3": 3,
        "4": 4,
        "5": 5,
        "6": 6,
        "7": 7,
        "8": 8,
        "9": 9,
        "More than 10": 10
    }
    steps = st.select_slider(
        "**12. How Many Steps Do You Walk In a Day?**",
        help="*(measured in units of thousands.)*",
        options=[
            "None",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "More than 10",
        ]
    )
    st.write("selected", steps)
    st.write("Mapped Steps Level:", steps_mapping[steps])

    vision_mapping = {
        "No clarity beyond today": 0,
        "few weeks": 1,
        "1 months": 2,
        "2-3 month": 3,
        "6 months": 4,
        "1 year": 5,
        "2 years": 6,
        "3–5 years": 7,
        "6–9 years": 8,
        "9–10 years": 9,
        "More than 10 years": 10
    }
    vision = st.select_slider(
        "**13. For how many years ahead is your life vision very clear?**",
        help="*(measured in units of hours.)*",
        options=[
            "No clarity beyond today",
            "few weeks",
            "1 months",
            "2-3 month",
            "6 months",
            "1 year",
            "2 years",
            "3–5 years",
            "6–9 years",
            "9–10 years",
            "More than 10 years",
        ]
    )
    st.write("selected", vision)
    st.write("Mapped Vision Level:", vision_mapping[vision])

    sleep_mapping = {
        "Not sleeping at all": 0,
        "Less than 4 hours": 1,
        "4 hours": 2,
        "5 hours": 3,
        "6 hours": 4,
        "7 hours": 5,
        "8 hours": 6,
        "9 hours": 7,
        "10 hours": 8,
        "11 hours": 9,
        "More than 11 hours": 10
    }
    sleep = st.select_slider(
        "**14. About how long do you typically sleep each night?**",
        help="*(measured in units of hours.)*",
        options=[
            "Not sleeping at all",
            "Less than 4 hours",
            "4 hours",
            "5 hours",
            "6 hours",
            "7 hours",
            "8 hours",
            "9 hours",
            "10 hours",
            "11 hours",
            "More than 11 hours",
        ]
    )
    st.write("selected", sleep)
    st.write("Mapped Sleep Level:", sleep_mapping[sleep])

    lostVacation_mapping = {
        "0 day": 0,
        "1 day": 1,
        "2 days": 2,
        "3 days": 3,
        "4-5 days": 4,
        "6-7 days": 5,
        "8-9 days": 6,
        "10-12 days": 7,
        "13-15 days": 8,
        "14-16 days": 9,
        "more than 16 days": 10
    }
    lostVacation = st.select_slider(
        "**15. How Many Days Do You Typicallly Lose Every Year?**",
        help="*(measured in units of days.)*",
        options=[
            "0 day",
            "1 day",
            "2 days",
            "3 days",
            "4-5 days",
            "6-7 days",
            "8-9 days",
            "10-12 days",
            "13-15 days",
            "14-16 days",
            "more than 16 days"
        ]
    )
    st.write("selected", lostVacation)
    st.write("Mapped Lost Vacation Level:", lostVacation_mapping[lostVacation])

    shout_mapping = {
        "Never": 0,
        "Almost never shout or sulk": 1,
        "Very rarely (a few times a year)": 2,
        "Rarely (once a month or less)": 3,
        "Occasionally (2–3 times a month)": 4,
        "Sometimes (about once a week)": 5,
        "Fairly often (2–3 times a week)": 6,
        "Often (4–5 times a week)": 7,
        "Very often (nearly every day)": 8,
        "Almost always (multiple times daily": 9,
        "Constantly shout or sulk": 10
    }
    shout = st.select_slider(
        "**16. How Many Times Do You Shout or Yell?**",
        help="*(measured in units of times.)*",
        options=[
            "Never",
            "Almost never shout or sulk",
            "Very rarely (a few times a year)",
            "Rarely (once a month or less)",
            "Occasionally (2–3 times a month)",
            "Sometimes (about once a week)",
            "Fairly often (2–3 times a week)",
            "Often (4–5 times a week)",
            "Very often (nearly every day)",
            "Almost always (multiple times daily",
            "Constantly shout or sulk",
        ]
    )
    st.write("selected", shout)
    st.write("Mapped Shout Level:", shout_mapping[shout])

    sufficient_income_mapping = {
        "Sufficient": 1,
        "Not sufficient": 2,
    }
    sufficient_income = st.radio(
        "**17. How sufficient is your income to cover your basic life expenses?**",
        [
            "Sufficient",
            "Not sufficient",
        ]
    )
    st.write("selected", sufficient_income)
    st.write("Mapped Sufficient Income Level:", sufficient_income_mapping[sufficient_income])

    personalAward_mapping = {
        "none": 0,
        "1": 1,
        "2": 2,
        "3-5": 3,
        "6-9": 4,
        "10-14": 5,
        "15-19": 6,
        "20-24": 7,
        "25-29": 8,
        "30-35": 9,
        "more than 35": 10
    }
    personalAward = st.select_slider(
        "**18. How Many Personal Awards Do You Have?**",
        help="*(Here, “recognitions” refers to any formal or informal acknowledgements you’ve received—such as awards, certificates, public praise, or other expressions of appreciation for your achievements or contributions.)*",
        options=[
            "none",
            "1",
            "2",
            "3-5",
            "6-9",
            "10-14",
            "15-19",
            "20-24",
            "25-29",
            "30-35",
            "more than 35",
        ]
    )
    st.write("selected", personalAward)
    st.write("Mapped Personal Award Level:", personalAward_mapping[personalAward])

    timeForPassion_mapping = {
        "never" :0,
        "1": 1,
        "2": 2,
        "3": 3,
        "4": 4,
        "5": 5,
        "6": 6,
        "7": 7,
        "8": 8,
        "9": 9,
        "More than 10": 10
    }
    timeForPassion = st.select_slider(
        "**19. How Many Hours Do You Spend Everyday On Your Passion?**",
        help="*(measured in units of hours.)*",
        options=[
            "never",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "More than 10",
        ]
    )
    st.write("selected", timeForPassion)
    st.write("Mapped Time For Passion Level:", timeForPassion_mapping[timeForPassion])

    weeklyMeditate_mapping = {
        "never" :0,
        "1": 1,
        "2": 2,
        "3": 3,
        "4": 4,
        "5": 5,
        "6": 6,
        "7": 7,
        "8": 8,
        "9": 9,
        "More than 10": 10
    }
    weeklyMeditate = st.select_slider(
        "**20. How Many Times Do You Meditate In a Week?**",
        help="*(measured in units of times.)*",
        options=[
            "never",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "More than 10",
        ]
    )
    st.write("selected", weeklyMeditate)
    st.write("Mapped Weekly Meditate Level:", weeklyMeditate_mapping[weeklyMeditate])





if st.button("Predict Health Status"):
    if not name or age == 0:
        st.warning("⚠️ Silakan isi *nama* dan *usia* terlebih dahulu sebelum melakukan prediksi.")
    else:
        # Grouping data
        input_data = {
            "FRUITS_VEGGIES": fruitVeggies_mapping[fruitVeggies],
            "DAILY_STRESS": stress_mapping[dailyStress],
            "PLACES_VISITED": placesVisited_mapping[placesVisited],
            "CORE_CIRCLE": coreCircle_mapping[coreCircle],
            "SUPPORTING_OTHERS": supportingOthers_mapping[supportingOthers],
            "SOCIAL_NETWORK": socialNetwork_mapping[socialNetwork],
            "ACHIEVEMENT": achievements_mapping[achievements],
            "DONATION": donations_mapping[donation],
            "BMI_RANGE": bmiRange_mapping[bmiRange],
            "TODO_COMPLETED": toDoCompletition_mapping[toDoCompletition],
            "FLOW": flow_mapping[flow],
            "DAILY_STEPS": steps_mapping[steps],
            "LIVE_VISION": vision_mapping[vision],
            "SLEEP_HOURS": sleep_mapping[sleep],
            "LOST_VACATION": lostVacation_mapping[lostVacation],
            "DAILY_SHOUTING": shout_mapping[shout],
            "SUFFICIENT_INCOME": sufficient_income_mapping[sufficient_income],
            "PERSONAL_AWARDS": personalAward_mapping[personalAward],
            "TIME_FOR_PASSION": timeForPassion_mapping[timeForPassion],
            "WEEKLY_MEDITATION": weeklyMeditate_mapping[weeklyMeditate],
            "AGE": age_mapping[classification_age],
            "GENDER": gender_numeric[gender]
        }       

        features_df = pd.DataFrame([input_data])

        # Normalisasi feature tertentu
        col_to_normalize = ['ACHIEVEMENT','FLOW','LIVE_VISION','LOST_VACATION','DAILY_SHOUTING','SUFFICIENT_INCOME','TIME_FOR_PASSION']
        normalized_feature = features_df.copy()
        normalized_feature[col_to_normalize] = pt.transform(normalized_feature[col_to_normalize])
        st.dataframe(normalized_feature)
        scaled_date = normalized_feature.copy()
        scaled_date = scaler.transform(normalized_feature)
        st.dataframe(scaled_date)
        # Prediksi model
        prediction = model.predict(scaled_date)
        
        st.success(f"Hasil Prediksi: {prediction[0]}")
    
    
    
    
    
# Footer
st.divider()
st.caption("© 2025 Good Health & Well-Being Prediction App | Built with ❤️ using Streamlit")