
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

from streamlit_drawable_canvas import st_canvas
from PIL import Image
from torchvision import transforms


# Page Configuration
st.set_page_config(
    page_title="MNIST Digit Recognition",
    page_icon="✍️",
    layout="centered"
)


# CNN Model Architecture

class CNN_3Conv(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc = nn.Linear(64 * 7 * 7, 10)

    def forward(self, x):

        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = F.relu(self.conv3(x))

        x = x.view(-1, 64 * 7 * 7)

        x = self.fc(x)

        return x



# Load Trained Model
@st.cache_resource
def load_model():

    model = CNN_3Conv()

    model.load_state_dict(
        torch.load("cnn_exp2.pth", map_location="cpu")
    )

    model.eval()

    return model


model = load_model()


# Page Title
st.title("MNIST Handwritten Digit Recognition")

st.write(
    "Draw a digit from 0 to 9 and let the CNN model recognize it."
)

st.success("CNN Exp.2 model loaded successfully!")


# Canvas Reset State
if "canvas_reset" not in st.session_state:
    st.session_state.canvas_reset = 0


# Drawing Section
st.subheader("Draw Your Digit")

selected_digit = st.selectbox(
    "Which digit are you drawing?",
    list(range(10))
)


# Drawing Canvas
canvas_result = st_canvas(
    fill_color="rgba(255, 255, 255, 0)",
    stroke_width=18,
    stroke_color="#FFFFFF",
    background_color="#000000",
    height=280,
    width=280,
    drawing_mode="freedraw",
    update_streamlit=True,
    key=f"digit_canvas_{st.session_state.canvas_reset}",
    return_image_data=True
)


# Buttons
col1, col2 = st.columns(2)

with col1:
    predict_button = st.button("Predict", use_container_width=True)

with col2:
    clear_button = st.button("Clear", use_container_width=True)


# Clear Canvas
if clear_button:

    st.session_state.canvas_reset += 1

    st.rerun()


# Predict Digit
if predict_button:

    if canvas_result.image_data is None:

        st.warning("Please draw a digit first.")

    else:

        # Convert canvas image to grayscale
        image = Image.fromarray(
            canvas_result.image_data.astype("uint8")
        ).convert("L")

        # Find digit boundaries
        bbox = image.point(
            lambda p: 255 if p > 30 else 0
        ).getbbox()

        if bbox is None:

            st.warning("Please draw a digit first.")

        else:

            # Crop the digit
            image = image.crop(bbox)

            # Resize while preserving proportions
            image.thumbnail((20, 20))

            # Create 28x28 black image
            final_image = Image.new("L", (28, 28), 0)

            # Center the digit
            x = (28 - image.width) // 2
            y = (28 - image.height) // 2

            final_image.paste(image, (x, y))

            # Convert image to tensor
            transform = transforms.ToTensor()

            input_tensor = transform(
                final_image
            ).unsqueeze(0)

            # Model Prediction
            with torch.no_grad():

                outputs = model(input_tensor)

                probabilities = torch.softmax(
                    outputs, dim=1
                )

                confidence, prediction = torch.max(
                    probabilities, dim=1
                )

            predicted_digit = prediction.item()
            confidence_value = confidence.item() * 100

            # Display Results
            st.subheader("Prediction Results")

            st.write(
                f"Your selected digit: **{selected_digit}**"
            )

            st.write(
                f"Model prediction: **{predicted_digit}**"
            )

            st.write(
                f"Confidence: **{confidence_value:.2f}%**"
            )
