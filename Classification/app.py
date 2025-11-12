import pandas as pd
import streamlit as st
import joblib

#page config
st.set_page_config(  #to change the name of the page, layout etc
    page_title="Spam detection App",
    page_icon="📧",
    layout="wide"
)



#Load model and vectorizer
@st.cache_resource
def load_model():
    model_data=joblib.load("spam_detector.joblib")
     #whenever we save model in navbase we need to use vectorizer because text has to 
    #converted number
    return model_data['model'],model_data['vectorizer']

try:
  model,vectorizer=load_model()

  #main ui 
  st.title('spam detector')
  st.write("enter a message to check ")
  message=st.text_area("enter a message to check ",height=100)
  if st.button("Predict"):
     if message:
       message =message.lower()
       message_vec=vectorizer.transform([message])
       prediction=model.predict(message_vec)
       probablity=model.predict_proba(message_vec)

       st.write("---")
       col1,col2=st.columns(2)
       with col1:
          if prediction[0]== 'spam':
             st.error('its likely to be spam ')
          else :
            st.success("its not a spam ")
       with col2:
            spam_prob=probablity[0][1]if model.classes_[1]=='spam' else probablity[0][0]
            st.metric(
               "spam probablity",
               f"{spam_prob*100:.2f}%")
        #show confidence bars
       st.write("Confidence Scores")
       st.progress(spam_prob,text="spam")
       st.progress(1-spam_prob,text="ham")
     else:
        st.warning("enter a message to check ")
                    
     #example messages
  with st.expander("🗄️Example Messages"):  # Works as a dropdown menu
        st.write("""
            **Spam Examples***
                 -"Congratulations! you have won a $1,000 Walmart gift card,click here to claim your prize"
                 "URGENT! yur account has been compromised, please rest your password immideiately"
                 "Get paid to work from home ! no experience requirded .Sign up now"

                 **Ham Exampoles**
                 -"Hey are we still in for kluknch tomorrow?"
                 -"Dont forget to bring your documnets for the meeting"
                 "Happy birthday wwishing you a Wonderful day filled with joy"
                 """)
       


except Exception as e:
    st.error(f"""Error loading model:{e}
    Please ensure:
    1.The 'spam_detector.joblib' file is in the correct location
    2.The saved file contains both the model and vectorizer.body
    3.All required packages and installed""")


    #footer
    st.markdown("---")
    st.markdown("Developed using Streamlit")
    st.stop()


