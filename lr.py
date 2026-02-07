from manim import *
from manim_voiceover import VoiceoverScene
import numpy as np
from manim_voiceover.services.base import SpeechService

import os

class MyFileService(SpeechService):
    def __init__(self, audio_dir="Intro"):
        """
        Custom voiceover service that uses pre-recorded audio files.
        Args:
            audio_dir: Folder where your MP3s are stored.
                       Expected naming: "0.mp3", "1.mp3", etc.
        """
        super().__init__()
        # self.audio_dir = audio_dir
        self.audio_dir = os.path.join("Audio", audio_dir)

    def generate_from_text(self, text, cache_dir=None, path=None, **kwargs):
        """
        Overrides the base service to return a pre-recorded audio file
        instead of generating one.
        """
        # Map the spoken text directly to a filename
        # (e.g., "0" -> "0.mp3")
        filename = f"{text}.mp3"
        filepath = os.path.join(self.audio_dir, filename)

        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Audio file not found: {filepath}")

        # Return the expected structure
        return {
            "original_audio": filepath,
            "final_audio": filepath,
            "input_text": text,
            "word_boundaries": None  # not needed unless you want per-word timing
        }


class Intro(VoiceoverScene):
    """Simple linear regression demo:
    - shows scatter points
    - draws an initial guess line
    - animates to the least-squares fit (closed form)
    """

    def construct(self):
        self.set_speech_service(MyFileService())

        color_map = {
            "y": YELLOW,
            "m": ORANGE,
            "x": TEAL,
            "b": PINK,
        }

        MathTex.set_default(tex_to_color_map=color_map)

        # self.add_sound("Audio/2.mp3")
        np.random.seed(1)

        # Data (toy dataset)
        title = Text("Linear Regression", font_size=40).to_edge(UP, buff=0.07)
        with self.voiceover(text="0"):
            self.play(Write(title))
        self.wait(0.8)
        # self.play(Write(title))
        # self.add_sound("./Audio/Intro/0.wav")


        x_start = 0
        x_end = 9

        true_slope = 1
        true_intercept = 0

        num_points = 11

        x = np.linspace(x_start+1, x_end-1, num_points)
        y = true_slope * x + true_intercept + np.random.normal(0, 1, num_points)

        pts = np.stack([x, y], axis=1)

        # Axes
        axes = Axes(
            x_range=[x_start, x_end, 1],
            y_range=[0, 10, 1],
            x_length=7,
            y_length=5,
            axis_config={"include_numbers": True},
        ).to_edge(DOWN, buff=0.2)

        # Plot points
        dots = VGroup(*[Dot(axes.c2p(X, Y), radius=0.05) for X, Y in pts])

        # ValueTrackers for slope (m) and intercept (b)
        m = ValueTracker(0.2)
        b = ValueTracker(0.5)

        # Line that always redraws to reflect m and b
        regression_line = always_redraw(
            lambda: Line(axes.c2p(x_start, m.get_value() * x_start + b.get_value()), axes.c2p(x_end, m.get_value() * x_end + b.get_value()), color=YELLOW)
        )

        # Labels for m and b (update with the line)
        formula = always_redraw(
            lambda: MathTex(
                "y=mx+b\\\\",
                f"m={m.get_value():.2f}\\\\",
                f"b={b.get_value():.2f}"
            ).to_corner(UR, buff=0.3)
        )

        # Build scene
        with self.voiceover(text="1"):
            self.play(Create(axes), FadeIn(dots))

        self.wait(0.6)

        # Show initial guess
        with self.voiceover(text="2"):
            self.play(Create(regression_line), Write(formula))
        self.wait(0.8)

        # Compute least-squares closed form solution
        X = np.vstack([pts[:, 0], np.ones(len(pts))]).T
        y = pts[:, 1]
        sol, *_ = np.linalg.lstsq(X, y, rcond=None)
        m_opt, b_opt = sol[0], sol[1]

        with self.voiceover(text="3"):
            # Animate to optimal line
            self.play(
                m.animate.set_value(m_opt),
                b.animate.set_value(b_opt),
                run_time=3,
                rate_func=smooth,
            )

        # Emphasize final line and show residuals as vertical segments
        residuals = VGroup()
        for x_i, y_i in pts:
            x_point = axes.coords_to_point(x_i, y_i)
            y_on_line = axes.coords_to_point(x_i, m_opt * x_i + b_opt)
            residuals.add(Line(y_on_line, x_point).set_stroke(width=2).set_opacity(0.8))

        with self.voiceover(text="4"):
            self.play(Create(residuals))
        
        with self.voiceover(text="5"):
            self.wait(2)
        
        self.play(FadeOut(*self.mobjects))
        self.wait(1)


# 1. Basic expression
class BasicExpression(VoiceoverScene):
    def construct(self):
        self.set_speech_service(MyFileService("BasicExpression"))

        color_map = {
            "y": YELLOW,
            "w^T": ORANGE,
            "x": TEAL,
            "b": PINK,
        }

        MathTex.set_default(tex_to_color_map=color_map)

        eq = MathTex("y", "=", "w^T", "x", "+", "b")
        # eq.set_color_by_tex("w", YELLOW)
        # eq.set_color_by_tex("x", BLUE)
        # eq.set_color_by_tex("b", GREEN)

        with self.voiceover(text="0"):
            self.play(Write(eq))

        self.wait(1)

        self.play(FadeOut(*self.mobjects))


class LinearRegressionProof(VoiceoverScene, MovingCameraScene):
    def construct(self):
        self.set_speech_service(MyFileService("LinearRegressionProof"))

        Y_COLOR = YELLOW
        X_COLOR = TEAL
        BETA_COLOR = ORANGE
        ERROR_COLOR = PURPLE

        camera_scaling = 1.1

        color_map = {
            "y": Y_COLOR, "y_i": Y_COLOR, "\\hat{y}": Y_COLOR, "y^T": Y_COLOR, r"\hat{y}": Y_COLOR,
            "X": X_COLOR, "x_{i": X_COLOR, "X^T": X_COLOR, r"\tilde{X}": X_COLOR, r"\tilde{X}^T": X_COLOR,
            "\\beta": BETA_COLOR, "\\hat{\\beta}": BETA_COLOR, "\\beta_": BETA_COLOR, "\\beta^T": BETA_COLOR,
            "\\epsilon": ERROR_COLOR, "\\epsilon_i": ERROR_COLOR,
            "{w}": ORANGE,
            "{b}": PINK,
        }

        no_color_map = {"tex_to_color_map": {}}

        MathTex.set_default(font_size=36, tex_to_color_map=color_map)
        Text.set_default(font_size=40)
        title_color = BLUE
        highlight_color = YELLOW

        # --- Title Scene ---
        title = Text("Deriving the Multiple Linear Regression Formula", color=title_color)
        with self.voiceover(text="0"):
            self.play(Write(title)); self.wait(2); self.play(FadeOut(title)); self.wait(1)

        # --- Introduction to the Equation ---
        intro_text = Tex("We start with the single-observation multiple linear regression equation:", **no_color_map).to_edge(UP)
        equation = MathTex(r"y_i = \beta_0 + \beta_1 x_{i1} + \dots + \beta_p x_{ip} + \epsilon_i").next_to(intro_text, DOWN, buff=0.5)
        with self.voiceover(text="1"):
            self.play(Write(intro_text))

        with self.voiceover(text="2"):
            self.play(Write(equation)); self.wait(0.3)

        # --- Transition to Matrix Form ---
        matrix_intro = Tex("For a dataset with 'n' observations, we can write this in matrix form:", **no_color_map).to_edge(UP)
        with self.voiceover(text="3"):
            self.play(Transform(intro_text, matrix_intro))

        self.wait(0.5)

        matrix_eq = MathTex(r"y = \tilde{X}\beta + \epsilon", font_size=48).next_to(intro_text, DOWN, buff=1.0)
        with self.voiceover(text="4"):
            self.play(Transform(equation, matrix_eq))
        self.wait(0.8)

        matrix2_eq = MathTex(r"\hat{y} = X{w} + {b} = \tilde{X}\beta", font_size=48).next_to(matrix_eq, DOWN, buff=1.0)
        with self.voiceover(text="5"):
            self.play(Write(matrix2_eq)); self.wait(2)

        # --- Defining the Matrices ---
        y_label = MathTex("y =")
        y_matrix = MathTex(r"\begin{bmatrix} y_1 \\ y_2 \\ \vdots \\ y_n \end{bmatrix}", **no_color_map)
        y_vec = VGroup(y_label, y_matrix).arrange(RIGHT, buff=0.2).shift(LEFT * 4.5)

        X_label = MathTex(r"\tilde{X} =")
        X_matrix = MathTex(r"\begin{bmatrix} 1 & x_{11} & \dots & x_{1p} \\ 1 & x_{21} & \dots & x_{2p} \\ \vdots & \vdots & \ddots & \vdots \\ 1 & x_{n1} & \dots & x_{np} \end{bmatrix}", **no_color_map)
        X_mat = VGroup(X_label, X_matrix).arrange(RIGHT, buff=0.2)

        X2_label = MathTex(r"X =")
        X2_matrix = MathTex(r"\begin{bmatrix} x_{11} & x_{12} & \dots & x_{1p} \\ x_{21} & x_{22} & \dots & x_{2p} \\ \vdots & \vdots & \ddots & \vdots \\ x_{n1} & x_{n2} & \dots & x_{np} \end{bmatrix}", **no_color_map)
        X2_mat = VGroup(X2_label, X2_matrix).arrange(RIGHT, buff=0.2).next_to(X_mat, DOWN, buff=1.0).align_to(X_mat, LEFT)

        beta_label = MathTex(r"\beta =")
        beta_matrix = MathTex(r"\begin{bmatrix} \beta_0 \\ \beta_1 \\ \vdots \\ \beta_p \end{bmatrix}", **no_color_map)
        beta_vec = VGroup(beta_label, beta_matrix).arrange(RIGHT, buff=0.2).shift(RIGHT * 4.5)

        w_label = MathTex(r"w =")
        w_matrix = MathTex(r"\begin{bmatrix} \beta_1 \\ \beta_2 \\ \vdots \\ \beta_p \end{bmatrix}", **no_color_map)
        w_vec = VGroup(w_label, w_matrix).arrange(RIGHT, buff=0.2).next_to(beta_vec, DOWN, buff=1.0).align_to(beta_vec, LEFT)

        b_label = MathTex(r"b =")
        b_matrix = MathTex(r"\begin{bmatrix} \beta_0 \\ \beta_0 \\ \vdots \\ \beta_0 \end{bmatrix}", **no_color_map)
        b_vec = VGroup(b_label, b_matrix).arrange(RIGHT, buff=0.2).next_to(X_mat, UP, buff=1.0)

        epsilon_label = MathTex(r"\epsilon =")
        epsilon_matrix = MathTex(r"\begin{bmatrix} \epsilon_1 \\ \epsilon_2 \\ \vdots \\ \epsilon_n \end{bmatrix}", **no_color_map)
        epsilon_vec = VGroup(epsilon_label, epsilon_matrix).arrange(RIGHT, buff=0.2).next_to(y_vec, DOWN, buff=1.0).align_to(y_vec, LEFT)
        self.play(FadeOut(intro_text), FadeOut(equation), FadeOut(matrix2_eq), self.camera.frame.animate.scale(camera_scaling).move_to(X_mat))
        # self.play(FadeOut(intro_text), FadeOut(equation), FadeOut(matrix2_eq))
        with self.voiceover(text="6"):
            self.play(LaggedStart(Write(y_vec), Write(X_mat), Write(beta_vec), Write(epsilon_vec), Write(X2_mat), Write(w_vec), Write(b_vec), lag_ratio=0.5)); self.wait(0.5)
        self.play(FadeOut(y_vec, X_mat, beta_vec, epsilon_vec, X2_mat, w_vec, b_vec))

        # --- The Goal: Minimize Error ---
        self.play(self.camera.frame.animate.scale(1/camera_scaling).move_to(ORIGIN))
        goal_text_p1 = Tex("Our Goal: Find the coefficients (")
        goal_text_p2 = MathTex(r"\beta", color=BETA_COLOR)
        goal_text_p3 = Tex(") that minimize the error.")
        goal_text = VGroup(goal_text_p1, goal_text_p2, goal_text_p3).arrange(RIGHT, buff=0.1).to_edge(UP)

        y_hat_eq = MathTex(r"\hat{y} = \tilde{X}\beta").next_to(goal_text, DOWN, buff=0.5)
        ssr_intro = Tex("We minimize the Sum of Squared Residuals (SSR):").next_to(y_hat_eq, DOWN, buff=1.0)
        ssr_sum = MathTex(r"SSR = \sum_{i=1}^{n} (y_i - \hat{y}_i)^2").next_to(ssr_intro, DOWN, buff=0.5)
        with self.voiceover(text="7"):
            self.play(Write(goal_text))
            self.play(Write(y_hat_eq)); self.wait(2)
            self.play(Write(ssr_intro), Write(ssr_sum)); self.wait(3)
        ssr_matrix_intro = Tex("In matrix form, this is:").next_to(ssr_sum, DOWN, buff=1.0)
        ssr_matrix = MathTex(r"SSR = (y - \tilde{X}\beta)^T (y - \tilde{X}\beta)", font_size=42).next_to(ssr_matrix_intro, DOWN, buff=0.5)
        with self.voiceover(text="8"):
            self.play(Write(ssr_matrix_intro))
            self.play(Write(ssr_matrix)); self.wait(1.5)

        # --- Expand the SSR ---
        # self.play(FadeOut(goal_text, y_hat_eq, ssr_intro, ssr_sum, ssr_matrix_intro), Transform(ssr_matrix, ssr_matrix.copy().next_to(expand_text, DOWN, buff=0.2))); self.play(Write(expand_text)); self.wait(1)
        self.play(FadeOut(goal_text, y_hat_eq, ssr_intro, ssr_sum, ssr_matrix_intro))
        # self.add(expand_text)
        # self.play(ssr_matrix.animate.next_to(expand_text, DOWN, buff=0.2))
        expand_text = Tex("Let's expand this expression:").to_edge(UP)
        step1 = MathTex(r"SSR = (y^T - (\tilde{X}\beta)^T)(y - \tilde{X}\beta)")
        step2 = MathTex(r"SSR = (y^T - \beta^T \tilde{X}^T)(y - \tilde{X}\beta)")
        step3 = MathTex(r"SSR = y^T y - y^T \tilde{X}\beta - \beta^T \tilde{X}^T y + \beta^T \tilde{X}^T \tilde{X}\beta")
        # step3 = MathTex(r"SSR = y^T y - y^T \tilde{X}\beta - \beta^T \tilde{X}^T y + \beta^T \tilde{X}^T \tilde{X}\beta").next_to(step2, DOWN)
        
        note_p1 = Tex("Note: ")
        note_p2 = MathTex(r"y^T \tilde{X}\beta")
        note_p3 = Tex(" is a scalar, so ")
        note_p4 = MathTex(r"(y^T \tilde{X}\beta)^T = \beta^T \tilde{X}^T y")
        note = VGroup(note_p1, note_p2, note_p3, note_p4).arrange(RIGHT, buff=0.1)
        step4 = MathTex(r"SSR = y^T y - 2\beta^T \tilde{X}^T y + \beta^T \tilde{X}^T \tilde{X}\beta")
        with self.voiceover(text="9"):
            self.play(Write(expand_text, run_time=0.4), ssr_matrix.animate.next_to(expand_text, DOWN, buff=0.2))
            step1.next_to(ssr_matrix, DOWN)
            step2.next_to(step1, DOWN)
            step3.next_to(step2, DOWN)
            note.next_to(step3, DOWN, buff=1.0)
            step4.next_to(note, DOWN, buff=1.0)
            self.play(Write(step1)); self.wait(0.5); self.play(Write(step2)); self.wait(0.5)
            self.play(Write(step3))
            self.wait(0.5)
            self.play(Write(note)); self.wait(0.5)
            self.play(Write(step4))
            self.wait(0.5)

        # --- Differentiation ---
        diff_text_p1 = Tex("To find the minimum, we differentiate SSR with respect to ", **no_color_map)
        diff_text_p2 = MathTex(r"\beta", color=BETA_COLOR)
        diff_text_p3 = Tex(" and set it to 0.")
        diff_text = VGroup(diff_text_p1, diff_text_p2, diff_text_p3).arrange(RIGHT, buff=0.1).to_edge(UP)
        # self.play(FadeOut(ssr_matrix, expand_text, step1, step2, step3, note), Transform(step4, step4.copy().next_to(diff_text, DOWN, buff=0.2)), Write(diff_text)); self.wait(2)
        self.play(FadeOut(ssr_matrix, expand_text, step1, step2, step3, note))
        derivative_eq = MathTex(r"{\partial(SSR) \over \partial\beta} = -2\tilde{X}^T y + 2\tilde{X}^T \tilde{X}\beta")
        set_to_zero = MathTex(r"{\partial(SSR) \over \partial\beta} = 0 \implies -2\tilde{X}^T y + 2\tilde{X}^T \tilde{X}\beta = 0")
        with self.voiceover(text="10"):
            self.play(Write(diff_text, run_time=0.8), step4.animate.next_to(diff_text, DOWN, buff=0.2))
            self.wait(1)
            derivative_eq.next_to(step4, DOWN, buff=0.2)
            set_to_zero.next_to(derivative_eq, DOWN, buff=1.0)
            self.play(Write(derivative_eq)); self.wait(1)
            self.play(Write(set_to_zero)); self.wait(1)
        rearrange1 = MathTex(r"2\tilde{X}^T \tilde{X}\beta = 2\tilde{X}^T y").next_to(set_to_zero, DOWN)
        normal_eq = MathTex(r"\tilde{X}^T \tilde{X}\beta = \tilde{X}^T y").next_to(rearrange1, DOWN)
        normal_eq_box = SurroundingRectangle(normal_eq, color=highlight_color)
        normal_eq_text = Tex("The Normal Equations").next_to(normal_eq_box, DOWN)
        with self.voiceover(text="11"):
            self.play(Write(rearrange1))
            self.wait(0.5)
            self.play(Write(normal_eq), Create(normal_eq_box), Write(normal_eq_text)); self.wait(3)

        # --- Final Formula ---
        no_color_map = {"tex_to_color_map": {}} # Local scope, so redefine it
        final_text_p1 = Tex("Finally, we solve for ", **no_color_map)
        final_text_p2 = MathTex(r"\beta", color=BETA_COLOR)
        final_text_p3 = Tex(" by multiplying by ", **no_color_map)
        final_text_p4 = MathTex(r"(\tilde{X}^T \tilde{X})^{-1}", color=X_COLOR)
        final_text_p5 = Tex(":", **no_color_map)
        final_text = VGroup(final_text_p1, final_text_p2, final_text_p3, final_text_p4, final_text_p5).arrange(RIGHT, buff=0.1).to_edge(UP)
        
        objects_to_fade = VGroup(step4, diff_text, derivative_eq, set_to_zero, rearrange1, normal_eq, normal_eq_box, normal_eq_text)
        self.wait(1)
        final_formula = MathTex(r"\hat{\beta} = (\tilde{X}^T \tilde{X})^{-1} \tilde{X}^T y", font_size=48).next_to(final_text, DOWN, buff=1.5)
        final_box = SurroundingRectangle(final_formula, color=BLUE, buff=0.2)
        self.play(FadeOut(objects_to_fade))
        with self.voiceover(text="12"):
            self.play(Write(final_text))
            self.play(Write(final_formula), Create(final_box)); self.wait(5)
        
        # --- End Screen ---
        self.play(FadeOut(VGroup(final_text, final_formula, final_box)))


        # --- Additional Notes / Conclusion ---
        conclusion_title = Text("Additional Notes", color=BLUE).to_edge(UP)
        with self.voiceover(text="13"):
            self.play(Write(conclusion_title)); self.wait(1.5)

        
        final_text_p1 = Tex("Finally, we solve for ", **no_color_map)
        final_text_p2 = MathTex(r"\beta", color=BETA_COLOR)
        final_text_p3 = Tex(" by multiplying by ", **no_color_map)
        final_text_p4 = MathTex(r"(\tilde{X}^T \tilde{X})^{-1}", color=X_COLOR)
        final_text_p5 = Tex(":", **no_color_map)
        final_text = VGroup(final_text_p1, final_text_p2, final_text_p3, final_text_p4, final_text_p5).arrange(RIGHT, buff=0.1).to_edge(UP)

        line11 = MathTex(
            r"\text{If }"
            r"\tilde{X}^T \tilde{X}"
            r"\text{ is ill-conditioned or singular, use a pseudo-inverse or regularization}\\",
            tex_to_color_map={r"\tilde{X}^T \tilde{X}": X_COLOR}
        )

        line12 = MathTex(
            r"\text{--- like ridge regression.}"
        ).next_to(line11, DOWN, aligned_edge=LEFT, buff=0.13).shift(RIGHT*2.5)

        point1 = VGroup(line11, line12).scale(0.9)

        point1.next_to(conclusion_title, DOWN, buff=1)


        with self.voiceover(text="14"):
            self.play(Write(point1)); self.wait(1)

        line21 = MathTex(
            r"\text{Numerically, computing }"
            r"(\tilde{X}^T \tilde{X})^{-1}\tilde{X}^T"
            r"\text{ directly can be unstable for large or collinear feature sets}",
            tex_to_color_map={r"(\tilde{X}^T \tilde{X})^{-1}\tilde{X}^T": X_COLOR},
        )

        line22 = MathTex(
            r"\text{--- QR decomposition or SVD are more robust.}"
        ).next_to(line21, DOWN, aligned_edge=LEFT, buff=0.13).shift(RIGHT * 3)

        # point2 = VGroup(line21, line22).arrange(
        #     DOWN,
        #     aligned_edge=LEFT,
        #     buff=0.15
        # ).scale(0.8)

        point2 = VGroup(line21, line22).scale(0.9)

        point2.next_to(point1, DOWN, buff=0.8)


        with self.voiceover(text="15"):
            self.play(Write(point2))
        
        self.wait(1)

        

        # Fade out to end scene
        self.play(FadeOut(VGroup(conclusion_title, point1, point2))); self.wait(1)
        final_thanks = Text("End of Derivation", color=YELLOW)
        with self.voiceover(text="16"):
            self.play(Write(final_thanks))
        self.play(FadeOut(final_thanks))


class Rlen(VoiceoverScene):
    def construct(self):
        # ----------------------------------------------------------------------
        # Scene 1: The Problem of Overfitting
        # ----------------------------------------------------------------------
        
        self.set_speech_service(MyFileService("Rlen"))

        overfitting_title = Text("The Problem: Overfitting", font_size=40).to_edge(UP, buff=0.15).set_z_index(1000)
        with self.voiceover(text="0"):
            self.play(Write(overfitting_title))
        self.wait(0.5)

        ax = Axes(x_range=[0, 10, 2], y_range=[0, 8, 2], x_length=8, y_length=5).next_to(overfitting_title, DOWN, buff=0.75)

        noisy_x = np.array([1, 2, 3, 3.5, 4.5, 5.5, 6.5, 8, 9])
        noisy_y = np.array([1.5, 2.2, 2.3, 4.5, 3.5, 6.0, 5.0, 7.5, 6.5])
        noisy_dots = VGroup(*[Dot(ax.c2p(x, y), color=YELLOW) for x, y in zip(noisy_x, noisy_y)])
        
        poly_coeffs = np.polyfit(noisy_x, noisy_y, deg=len(noisy_x) - 1)
        overfit_curve = ax.plot(lambda x: np.polyval(poly_coeffs, x), color=RED, x_range=[noisy_x.min(), noisy_x.max()])
        
        overfit_label = Text("Perfect Fit... Too Perfect!", font_size=24, color=ORANGE).next_to(ax.c2p(5.5, 6.0), UP, buff=0.35).shift(UP * 0.5 + LEFT * 0.2)
        overfitting_text = Text("This is OVERFITTING", font_size=36, color=ORANGE).next_to(ax, DOWN, buff=0.5).shift(LEFT)

        with self.voiceover(text="1"):
            self.play(Create(ax))
            self.play(FadeIn(noisy_dots, scale=0.5))
        self.wait(0.5)

        with self.voiceover(text="2"):
            self.play(Create(overfit_curve))
        self.wait(0.5)
        
        with self.voiceover(text="3"):
            self.play(Write(overfit_label))
        self.wait(0.5)
        
        with self.voiceover(text="4"):
            self.play(Write(overfitting_text))
            self.wait(3)

        self.play(FadeOut(VGroup(ax, noisy_dots, overfit_curve, overfit_label, overfitting_text, overfitting_title)))
        
        # ----------------------------------------------------------------------
        # Scene 2: The Solution - Regularization (with conceptual bridge)
        # ----------------------------------------------------------------------
        
        sol_title = Text("The Solution: Regularization", font_size=40).to_edge(UP, buff=0.15)
        regularized_formula = MathTex(r"\text{Loss}", r"=", r"\text{Error Term}", r"+", r"\text{Penalty Term}").scale(1.2)
        regularized_formula.set_color_by_tex("Penalty", RED)
        explainer1 = Text("Overfitting is caused by a model's coefficients (β) becoming too large.", font_size=30).next_to(regularized_formula, DOWN, buff=0.8)
        explainer2 = Text("This problem occurs in many models, including linear regression.", font_size=30).move_to(explainer1)
        explainer3 = Text("Let's use a simple linear model to see how the penalty works.", font_size=30).move_to(explainer1)
        
        with self.voiceover(text="5"):
            self.play(Write(sol_title))
            self.play(Write(regularized_formula))
            self.wait(2)

            # --- NEW: Create the conceptual bridge ---
            self.play(Write(explainer1))
            self.wait(2)
        
            self.play(Transform(explainer1, explainer2))
            self.wait(3)
        
            self.play(Transform(explainer1, explainer3))
            self.wait(3)
        
        self.play(FadeOut(VGroup(sol_title, regularized_formula, explainer1)))

        # ----------------------------------------------------------------------
        # Helper Function to create the base plot for regularization scenes
        # ----------------------------------------------------------------------
        def create_base_plot():
            ax_coeffs = Axes(
                x_range=[-3, 3, 1], y_range=[-3, 3, 1],
                x_length=6, y_length=6,
                axis_config={"include_tip": False}
            ).shift(RIGHT * 2.5 + DOWN * 0.5)
            
            x_label = ax_coeffs.get_x_axis_label(r"\beta_1")
            y_label = ax_coeffs.get_y_axis_label(r"\beta_2").shift(UP * 0.05 + LEFT * 0.18)
            
            ols_sol_coord = ax_coeffs.c2p(2, 2.5)
            loss_contours = VGroup(*[
                Ellipse(width=w, height=h, color=BLUE_B).move_to(ols_sol_coord)
                for w, h in [(1, 1.5), (2, 3), (3, 4.5)]
            ])
            
            ols_dot = Dot(ols_sol_coord, color=RED)
            ols_label = MathTex(r"\text{OLS Solution}", font_size=24, color=RED).next_to(ols_dot, UP, buff=0.1).set_z_index(1001)
            
            return {
                "axes": ax_coeffs, "labels": VGroup(x_label, y_label), "contours": loss_contours,
                "ols_dot": ols_dot, "ols_label": ols_label
            }

        # ----------------------------------------------------------------------
        # Scene 3: Ridge Regression (L2)
        # ----------------------------------------------------------------------
        
        ridge_title = Text("Ridge Regression (L2 Penalty)", font_size=40).to_edge(UP, buff=0.15)
        ridge_formula = MathTex(r"\text{Penalty}", r"=", r"\lambda \sum_{i=1}^{n}", r"\beta_i^2").scale(1.2)
        ridge_formula.set_color_by_tex("Penalty", RED).set_color_by_tex(r"\beta_i^2", YELLOW)
        with self.voiceover(text="6"):
            self.play(Write(ridge_title))

            self.play(Write(ridge_formula)); self.wait(3)
        
        self.play(ridge_formula.animate.to_edge(LEFT, buff=0.5).scale(0.8))
        self.play(ridge_title.animate.shift(LEFT).scale(0.9))

        ridge_plot_elements = create_base_plot()
        
        ridge_radius = np.sqrt(18/np.pi)
        x = 1.6
        y = np.sqrt(ridge_radius**2 - x**2)
        ridge_sol_coord = ridge_plot_elements["axes"].c2p(x, y)
        l2_constraint = Circle(radius=ridge_radius, color=YELLOW).move_to(ridge_plot_elements["axes"].c2p(0, 0))
        
        ridge_dot = Dot(ridge_sol_coord, color=GREEN)
        ridge_label = MathTex(r"\text{Ridge Solution}", font_size=24, color=GREEN).next_to(ridge_dot, DL, buff=0.0).set_z_index(1002)
        
        base_ridge_plot = VGroup(*[ridge_plot_elements[k] for k in ["axes", "labels", "contours", "ols_dot", "ols_label"]])

        with self.voiceover(text="7"):
            self.play(Create(base_ridge_plot)); self.wait(1)
            self.play(Create(l2_constraint))
        
        ols_dot_copy = ridge_plot_elements["ols_dot"].copy()
        ols_label_copy = ridge_plot_elements["ols_label"].copy()

        with self.voiceover(text="8"):
            self.play(Transform(ols_dot_copy, ridge_dot), Transform(ols_label_copy, ridge_label)); self.wait(4)
        
        scene3_objects_to_fade = VGroup(base_ridge_plot, l2_constraint, ols_dot_copy, ols_label_copy, ridge_dot, ridge_label)
        self.play(FadeOut(ridge_title, ridge_formula, scene3_objects_to_fade))

        # ----------------------------------------------------------------------
        # Scene 4: Lasso Regression (L1)
        # ----------------------------------------------------------------------

        lasso_title = Text("Lasso Regression (L1 Penalty)", font_size=40).to_edge(UP, buff=0.15)
        lasso_formula = MathTex(r"\text{Penalty}", r"=", r"\lambda \sum_{i=1}^{n}", r"|\beta_i|").scale(1.2)
        lasso_formula.set_color_by_tex("Penalty", RED).set_color_by_tex(r"|\beta_i|", YELLOW)
        
        with self.voiceover(text="9"):
            self.play(Write(lasso_title))

            self.play(Write(lasso_formula)); self.wait(3)
        
        self.play(lasso_formula.animate.to_edge(LEFT, buff=0.5).scale(0.8))
        self.play(lasso_title.animate.shift(LEFT).scale(0.9))

        lasso_plot_elements = create_base_plot()
        
        lasso_radius = 3
        x = 1.5
        y = 3 - x
        lasso_sol_coord = lasso_plot_elements["axes"].c2p(x, y)
        l1_constraint = Polygon(
            lasso_plot_elements["axes"].c2p(lasso_radius, 0), lasso_plot_elements["axes"].c2p(0, lasso_radius),
            lasso_plot_elements["axes"].c2p(-lasso_radius, 0), lasso_plot_elements["axes"].c2p(0, -lasso_radius),
            color=YELLOW, stroke_width=4
        )
        
        lasso_dot = Dot(lasso_sol_coord, color=GREEN)
        lasso_label = MathTex(r"\text{Lasso Solution}", font_size=24, color=GREEN).next_to(lasso_dot, DL, buff=0.0).set_z_index(1003)
        
        feature_selection_text = MathTex(r"\text{Notice: } \beta_2 = 0!", font_size=36, color=YELLOW).next_to(lasso_plot_elements["axes"], DOWN, buff=0.2).shift(LEFT*3.1 + UP*0.6)
        feature_selection_explainer = Text("Lasso can perform feature selection!", font_size=24).next_to(feature_selection_text, DOWN, buff=0.1)

        base_lasso_plot = VGroup(*lasso_plot_elements.values())

        with self.voiceover(text="10"):
            self.play(Create(base_lasso_plot))
            self.wait(1); self.play(Create(l1_constraint))
        
        ols_dot_copy_2 = lasso_plot_elements["ols_dot"].copy()
        ols_label_copy_2 = lasso_plot_elements["ols_label"].copy()

        with self.voiceover(text="11"):
            self.play(Transform(ols_dot_copy_2, lasso_dot), Transform(ols_label_copy_2, lasso_label))

            self.wait(1)

            self.play(
                lasso_plot_elements["ols_dot"].animate.shift(RIGHT * x + DOWN * (3-x)),
                lasso_plot_elements["ols_label"].animate.shift(RIGHT * x + DOWN * (3-x)),
                lasso_plot_elements["contours"].animate.shift(RIGHT * x + DOWN * (3-x)),
                ols_dot_copy_2.animate.shift(RIGHT * x + DOWN * (3-x)),
                ols_label_copy_2.animate.shift(RIGHT * x + DOWN * (3-x)),
                run_time=3
            )

            self.wait(2)
            self.play(Write(feature_selection_text)); self.play(Write(feature_selection_explainer))
            self.wait(2)

        # scene4_objects_to_fade = VGroup(base_lasso_plot, l1_constraint, ols_dot_copy_2, ols_label_copy_2, lasso_dot, lasso_label, feature_selection_text, feature_selection_explainer)
        self.play(FadeOut(lasso_title, lasso_formula, base_lasso_plot, l1_constraint, ols_dot_copy_2, ols_label_copy_2, feature_selection_text, feature_selection_explainer))

        # ----------------------------------------------------------------------
        # Scene 5: Elastic Net Regression
        # ----------------------------------------------------------------------
        
        enet_title = Text("Elastic Net (L1 + L2)", font_size=40).to_edge(UP, buff=0.15)
        enet_formula = MathTex(r"\text{Penalty}", r"=", r"\lambda \left[\,", r"\alpha \sum |\beta_i|", r"+", r"(1-\alpha) \sum \beta_i^2", r"\,\right]").scale(1.2)
        enet_formula.set_color_by_tex("Penalty", RED).set_color_by_tex(r"|\beta_i|", YELLOW).set_color_by_tex(r"\beta_i^2", PURPLE)
        l1_brace = Brace(enet_formula.get_part_by_tex(r"|\beta_i|"), DOWN)
        l2_brace = Brace(enet_formula.get_part_by_tex(r"\beta_i^2"), DOWN)
        l1_label = l1_brace.get_text("Lasso Part").scale(0.8)
        l2_label = l2_brace.get_text("Ridge Part").scale(0.8)

        # enet_formula = MathTex(r"\text{Penalty}", r"=", r"\lambda_1 \sum |\beta_i|", r"+", r"\lambda_2 \sum \beta_i^2").scale(1.2)
        with self.voiceover(text="12"):
            self.play(Write(enet_title))
            self.play(Write(enet_formula))
        
            self.play(GrowFromCenter(l1_brace), Write(l1_label)); self.play(GrowFromCenter(l2_brace), Write(l2_label)); self.wait(3)
        
        self.play(FadeOut(l1_brace, l1_label, l2_brace, l2_label), enet_formula.animate.scale(0.8).to_edge(LEFT, buff=0.4).shift(DOWN * 3.2))

        enet_plot_elements = create_base_plot()
        
        t = 3        # size of the constraint region
        alpha = 0.5

        sol_x = 1.5
        sol_y = 1.5

        # Create hybrid L1+L2 shape
        # Sample points around the unit circle and interpolate between L1 and L2 norms
        n_points = 400
        angles = np.linspace(0, 2 * np.pi, n_points)
        points = []

        for theta in angles:
            # L1 boundary radius for angle theta
            r_l1 = t / (abs(np.cos(theta)) + abs(np.sin(theta)))
            # L2 boundary radius for same angle
            r_l2 = t / np.sqrt(2)
            # Interpolate (this is an intuitive blend, not exact formula)
            r_mix = alpha * r_l1 + (1 - alpha) * r_l2
            x = r_mix * np.cos(theta)
            y = r_mix * np.sin(theta)
            points.append(enet_plot_elements["axes"].c2p(x, y))

        enet_constraint = Polygon(*points, color=PURPLE)

        enet_sol_coord = enet_plot_elements["axes"].c2p(sol_x, sol_y)
        
        enet_dot = Dot(enet_sol_coord, color=GREEN)
        enet_label = MathTex(r"\text{Elastic Net}", r"\\", r"\text{Solution}", font_size=24, color=GREEN, tex_to_color_map={'[1]':BLACK}).next_to(enet_dot, DL, buff=0.0).set_z_index(1004)
        # enet_explainer = Text("Combines benefits of both!", font_size=24).next_to(enet_plot_elements["axes"], DOWN, buff=0.2)
        
        base_enet_plot = VGroup(*enet_plot_elements.values())
        ols_dot_copy_3 = enet_plot_elements["ols_dot"].copy()
        ols_label_copy_3 = enet_plot_elements["ols_label"].copy()

        with self.voiceover(text="13"):
            self.play(Create(base_enet_plot))
            self.wait(1); self.play(Create(enet_constraint))
        
            self.play(Transform(ols_dot_copy_3, enet_dot), Transform(ols_label_copy_3, enet_label))
        
        # self.play(Write(enet_explainer)); self.wait(4)
        self.wait(3)
        
        # scene5_objects_to_fade = VGroup(base_enet_plot, enet_constraint, ols_dot_copy_3, ols_label_copy_3, enet_dot, enet_label, enet_explainer)
        scene5_objects_to_fade = VGroup(base_enet_plot, enet_constraint, ols_dot_copy_3, ols_label_copy_3, enet_dot, enet_label)
        self.play(FadeOut(enet_title, enet_formula, scene5_objects_to_fade))

        # ----------------------------------------------------------------------
        # Scene 6: Summary
        # ----------------------------------------------------------------------
        
        summary_title = Text("Summary: Regularization Methods", font_size=40).to_edge(UP, buff=0.2)

        ridge_summary = BulletedList("Ridge (L2)", "Shrinks coefficients", "Doesn't set them to zero", "Constraint: Circle", font_size=32).to_edge(LEFT, buff=0.2)
        lasso_summary = BulletedList("Lasso (L1)", "Shrinks coefficients", "Can set them to zero", "Performs Feature Selection", "Constraint: Square", font_size=32)
        enet_summary = BulletedList("Elastic Net", "Combines L1 and L2", "Can perform Feature Selection", "Good for correlated features", "Constraint: Squircle", font_size=32).to_edge(RIGHT, buff=0.1)

        ridge_summary.align_to(lasso_summary, UP)

        with self.voiceover(text="14"):
            self.play(Write(summary_title))
        self.wait(0.5)
        
        with self.voiceover(text="15"):
            self.play(Write(ridge_summary))
        self.wait(0.5)
        
        with self.voiceover(text="16"):
            self.play(Write(lasso_summary))
        self.wait(0.5)
        
        with self.voiceover(text="17"):
            self.play(Write(enet_summary))
        self.wait(1)
        
        with self.voiceover(text="18"):
            self.wait(3)
        
        self.play(FadeOut(VGroup(summary_title, ridge_summary, lasso_summary, enet_summary)))
        self.wait(1)


class GradientDescent(VoiceoverScene, ThreeDScene):
    def construct(self):
        self.set_speech_service(MyFileService("GradientDescent"))

        # --- Configurable Parameters ---
        np.random.seed(0)
        num_points = 20
        learning_rate = 0.2
        iterations = 35
        surface_resolution = 15
        
        # --- True Parameters for Data Generation ---
        true_slope = 2
        true_intercept = 1
        x_range = [-2, 2, 1]
        
        # --- Generate Data ---
        x_data = np.linspace(x_range[0] + 0.5, x_range[1] - 0.5, num_points)
        y_data = true_slope * x_data + true_intercept + np.random.normal(0, 0.5, num_points)

        # --- Scene Setup ---
        title = Text("Gradient Descent for Linear Regression", font_size=40).to_edge(UP, buff=0.07)

        with self.voiceover(text="0"):
            self.play(Write(title))
        self.wait(0.8)

        # --- Create 2D Plot (left side) ---
        ax_2d = Axes(
            x_range=x_range,
            y_range=[-4, 6, 1],
            axis_config={"color": BLUE},
            x_length=6,
            y_length=6,
        ).to_edge(LEFT, buff=0.5)
        
        ax_2d_title = Text("1. Regression Fit", font_size=24).next_to(ax_2d, DOWN, buff=0.2)
        dots = VGroup(*[Dot(ax_2d.c2p(x, y), color=YELLOW) for x, y in zip(x_data, y_data)])
        
        # --- Calculate and Plot True OLS Line ---
        X_b = np.c_[np.ones((num_points, 1)), x_data]
        theta_best = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(y_data)
        
        true_ols_line = ax_2d.plot(lambda x: theta_best[1] * x + theta_best[0], color=GREEN)
        dashed_ols_line = DashedVMobject(true_ols_line, num_dashes=20, dashed_ratio=0.8)
        true_ols_label = MathTex("True Fit", color=GREEN, font_size=24).next_to(true_ols_line, UR, buff=-0.75).shift(RIGHT * 0.1)
        
        with self.voiceover(text="1"):
            self.play(Create(ax_2d), Write(ax_2d_title))
            self.play(AnimationGroup(*[FadeIn(dot, scale=0.5) for dot in dots], lag_ratio=0.1))

            self.play(Create(dashed_ols_line), Write(true_ols_label))
            self.wait(1)

        # --- Create 3D Plot (right side) ---
        ax_3d = ThreeDAxes(
            x_range=[-2, 4, 1], y_range=[-1, 3, 1], z_range=[0, 15, 5],
            x_length=6, y_length=5.5, z_length=4,
        ).to_edge(RIGHT, buff=0.4)
        
        ax_3d_title = Text("2. Loss Function (MSE)", font_size=24).next_to(ax_3d, DOWN, buff=0.2)
        current_pos = ax_3d_title.get_center()
        ax_3d_title.move_to([current_pos[0], current_pos[1], 0]).shift(DOWN * 0.5)
        
        def cost_function(m, b):
            y_pred = m * x_data + b
            return np.mean((y_pred - y_data) ** 2)

        loss_surface = Surface(
            lambda m, b: ax_3d.c2p(m, b, cost_function(m, b)),
            u_range=[-2, 4], v_range=[-1, 3],
            resolution=(surface_resolution, surface_resolution), fill_opacity=0.7,
            checkerboard_colors=[TEAL, TEAL_E]
        )

        ideal_m, ideal_b = theta_best[1], theta_best[0]
        min_cost = cost_function(ideal_m, ideal_b)
        ideal_point_3d = Dot3D(ax_3d.c2p(ideal_m, ideal_b, min_cost), color=GREEN, radius=0.15)
        
        with self.voiceover(text="2"):
            self.play(FadeIn(ax_3d), Write(ax_3d_title))
            self.play(Create(loss_surface))
        self.wait(0.5)
        
        with self.voiceover(text="3"):
            self.play(Create(ideal_point_3d))
            self.wait(1)

        self.move_camera(phi=0 * DEGREES, theta=-90 * DEGREES, zoom=0.9)
        # self.play(title.animate.to_edge(UP, buff=0.07))
        self.play(title.animate.shift(UP * 0.1))

        # --- Gradient Descent Visualization using ValueTrackers and always_redraw ---
        m_val = ValueTracker(-1.5)
        b_val = ValueTracker(-0.5)

        # Use always_redraw to define objects that automatically update whenever
        # m_val or b_val changes. This is more stable than the .add_updater() method.
        line_2d = always_redraw(lambda: ax_2d.plot(lambda x: m_val.get_value() * x + b_val.get_value(), color=interpolate_color(RED, GREEN, m_val.get_value() / ideal_m if ideal_m != 0 else 0)))
        point_3d = always_redraw(lambda: Dot3D(ax_3d.c2p(m_val.get_value(), b_val.get_value(), cost_function(m_val.get_value(), b_val.get_value()))).set_color(interpolate_color(RED, GREEN, m_val.get_value() / ideal_m if ideal_m != 0 else 0)))
        path_3d = TracedPath(point_3d.get_center, stroke_color=ORANGE, stroke_width=6)
        
        # Add the objects to the scene so they start drawing themselves on every frame.
        with self.voiceover(text="4"):
            self.add(line_2d, point_3d, path_3d)
            self.wait(1)

        # --- FINAL FIX: Use always_redraw for trackers to guarantee correct positioning ---
        m_label = MathTex("m = ", tex_to_color_map={"m": ORANGE})
        b_label = MathTex("b = ", tex_to_color_map={"b": PINK})
        cost_label = MathTex("Cost = ")

        # Create trackers that redraw and reposition themselves every frame.
        m_tracker_val = always_redraw(lambda: DecimalNumber(m_val.get_value(), num_decimal_places=2, font_size=36).next_to(m_label, RIGHT))
        b_tracker_val = always_redraw(lambda: DecimalNumber(b_val.get_value(), num_decimal_places=2, font_size=36).next_to(b_label, RIGHT))
        cost_tracker_val = always_redraw(lambda: DecimalNumber(cost_function(m_val.get_value(), b_val.get_value()), num_decimal_places=2, font_size=36).next_to(cost_label, RIGHT))

        # Group the static labels and the dynamic values.
        m_group = VGroup(m_label, m_tracker_val)
        b_group = VGroup(b_label, b_tracker_val)
        cost_group = VGroup(cost_label, cost_tracker_val)
        
        # We arrange the VGroups once; the objects inside will update their positions.
        tracker_vgroup = VGroup(m_group, b_group, cost_group).arrange(RIGHT, buff=0.8)
        
        # Flag the group as fixed first, then position it. This is crucial.
        self.add_fixed_in_frame_mobjects(tracker_vgroup)
        tracker_vgroup.to_edge(DOWN, buff=0.1).to_edge(LEFT, buff=0.5)
        
        # Animate the appearance of this stable group.
        with self.voiceover(text="5"):
            self.play(Write(tracker_vgroup))
            self.wait(1)

        # Gradient Descent Loop
        m, b = m_val.get_value(), b_val.get_value()

        # Adam optimizer parameters
        beta1 = 0.85
        beta2 = 0.96
        epsilon = 1e-8

        m_m, m_b = 0, 0  # first moment estimates
        v_m, v_b = 0, 0  # second moment estimates

        with self.voiceover(text="6"):
            for i in range(iterations):
                y_pred = m * x_data + b
                grad_m = -2 * np.mean(x_data * (y_data - y_pred))
                grad_b = -2 * np.mean(y_data - y_pred)

                # --- Adam update ---
                m_m = beta1 * m_m + (1 - beta1) * grad_m
                m_b = beta1 * m_b + (1 - beta1) * grad_b

                v_m = beta2 * v_m + (1 - beta2) * (grad_m ** 2)
                v_b = beta2 * v_b + (1 - beta2) * (grad_b ** 2)

                # Bias correction
                m_m_hat = m_m / (1 - beta1 ** (i + 1))
                m_b_hat = m_b / (1 - beta1 ** (i + 1))
                v_m_hat = v_m / (1 - beta2 ** (i + 1))
                v_b_hat = v_b / (1 - beta2 ** (i + 1))

                # Parameter updates
                m -= learning_rate * m_m_hat / (np.sqrt(v_m_hat) + epsilon)
                b -= learning_rate * m_b_hat / (np.sqrt(v_b_hat) + epsilon)

                self.play(
                    m_val.animate.set_value(m),
                    b_val.animate.set_value(b),
                    run_time=0.2,
                    rate_func=linear
                )
                self.wait(1/15)

        with self.voiceover(text="7"):
            self.wait(2)
        
        # Remove the always_redraw objects before the final fade out.
        self.remove(line_2d, point_3d, path_3d, tracker_vgroup)
        
        self.play(FadeOut(
            title, ax_2d, ax_2d_title, dots, dashed_ols_line, 
            true_ols_label, ax_3d, ax_3d_title, loss_surface, 
            ideal_point_3d,
            line_2d, point_3d, path_3d, tracker_vgroup # Include last state for fade out
        ))
        self.wait(1)

def fit_polynomial_least_squares(x, y, degree):
    """
    Return coefficients for polynomial fit of given degree using least squares
    (design matrix uses columns [1, x, x^2, ...]).
    Coefficients are in increasing power order: [beta0, beta1, beta2, ...].
    """
    # design (Vandermonde) with increasing powers
    X = np.vander(x, N=degree + 1, increasing=True)  # shape (n, degree+1)
    # least squares solution
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta, X

def poly_predict(beta, x):
    # beta: array length D+1, x: array
    powers = np.vander(x, N=beta.size, increasing=True)
    return powers @ beta

class PolynomialRegression(VoiceoverScene):
    def construct(self):
        self.set_speech_service(MyFileService("PolynomialRegression"))

        X_COLOR = TEAL
        BETA_COLOR = ORANGE
        Y_COLOR = YELLOW
        PHI_COLOR = PURE_BLUE

        color_map = {
            "y": Y_COLOR, "y_i": Y_COLOR, "\\hat{y}": Y_COLOR, "y^T": Y_COLOR, r"\hat{y}": Y_COLOR,
            "X": X_COLOR, "x_{i": X_COLOR, "X^T": X_COLOR, r"\tilde{X}": X_COLOR, r"\tilde{X}^T": X_COLOR,
            "\\beta": BETA_COLOR, "\\hat{\\beta}": BETA_COLOR, "\\beta_": BETA_COLOR, "\\beta^T": BETA_COLOR,
            # r"\varphi(x)": PHI_COLOR, r"\varphi(x)^\T": PHI_COLOR
        }

        MathTex.set_default(tex_to_color_map=color_map)

        no_color_map = {"tex_to_color_map": {}}

        def function(x):
            x2 = 1.8 * x
            return np.sin(3 * x2) + 1 + x2 + x2 ** 2 / 3

        np.random.seed(0)

        # --- Data generation ---
        x = np.linspace(-1, 1, 60)
        y_true = function(x)
        y = y_true + np.random.normal(0, 0.06, size=x.shape)

        # Axes and points
        ax = Axes(
            x_range=[-1.2, 1.2, 0.5],
            y_range=[-1, 3.5, 1],
            x_length=8,
            y_length=5,
            axis_config={"include_tip": False},
        ).to_edge(LEFT, buff=0.2)

        title = Text("Polynomial Regression = Linear in coefficients", font_size=32).to_edge(UP, buff=0.1)

        with self.voiceover(text="0"):
            self.play(Write(title))
        self.wait(0.8)

        dots = VGroup(*[Dot(ax.c2p(float(xi), float(yi)), radius=0.035) for xi, yi in zip(x, y)])
        with self.voiceover(text="1"):
            self.play(Create(ax), run_time=0.7)
            self.play(LaggedStartMap(FadeIn, dots, lag_ratio=0.01), run_time=1.0)
            self.wait(0.4)

        # ---- Sample φ(x) visualization ----
        sample_x = 0.75
        sample_y = function(sample_x)
        sample_dot = Dot(ax.c2p(sample_x, sample_y), color=YELLOW, radius=0.06)
        sample_label = MathTex(r"x = " + f"{sample_x:.2f}").scale(0.7).next_to(sample_dot, DOWN, buff=0.2)
        sample_group = VGroup(sample_dot, sample_label)

        deg_vis = 3
        phi_vals = [sample_x ** i for i in range(0, deg_vis + 1)]
        phi_boxes = VGroup()
        for val in phi_vals:
            rect = Square(side_length=0.8).set_fill(GRAY, opacity=0.12).set_stroke(width=1)
            tex = MathTex(str(round(val, 3))).scale(0.6)
            box = VGroup(rect, tex)
            tex.move_to(rect.get_center())
            phi_boxes.add(box)
        phi_boxes.arrange(RIGHT, buff=0.12)
        phi_title = MathTex(r"\varphi(x) = [1, x, x^2, x^3]").scale(0.7).next_to(phi_boxes, UP)
        phi_group = VGroup(phi_title, phi_boxes).to_corner(UR).shift(DOWN * 0.2 + LEFT * 0.2)

        arrow = Arrow(sample_dot.get_top(), phi_group.get_bottom() + DOWN * 0.05, buff=0.05)

        with self.voiceover(text="2"):
            self.play(Write(sample_group))
            self.play(Create(arrow), FadeIn(phi_group))
            self.wait(0.8)

        mat_title = MathTex(r"\text{Vandermonde (design) matrix}", font_size=28)
        mat = MathTex(
            r"\tilde{X} = \begin{bmatrix} 1 & x_1 & x_1^2 & x_1^3 & \hdots \\"
            r"1 & x_2 & x_2^2 & x_2^3 & \hdots \\"
            r"\vdots & \vdots & \vdots & \vdots & \ddots \end{bmatrix}"
        ).scale(0.6)
        mat_group = VGroup(mat_title, mat).arrange(DOWN, buff=0.2).next_to(phi_group, DOWN, buff=0.5)
        phi = MathTex(r"\varphi(x) = \begin{bmatrix} 1 \\ x \\ x^2 \\ x^3 \end{bmatrix}").scale(0.8).next_to(mat, DOWN, buff=0.4)

        with self.voiceover(text="3"):
            self.play(FadeIn(mat_group))
            self.wait(0.8)
            self.play(Write(phi))
            self.wait(2.5)
            self.play(FadeOut(phi))

        normal = MathTex(r"\beta = (\tilde{X}^\top \tilde{X})^{-1} \tilde{X}^\top y").scale(0.8)
        linear_form = MathTex(r"\hat{y}(x) = \varphi(x)^\top \beta").scale(0.8)
        formulas = VGroup(normal, linear_form).arrange(DOWN, buff=0.3).to_corner(DR, buff=0.1).shift(UP + LEFT * 0.4)
        with self.voiceover(text="4"):
            self.play(Write(formulas))
            self.wait(1.0)

        self.play(FadeOut(phi_group), FadeOut(arrow), FadeOut(mat_group))
        self.wait(0.4)

        # --- Fit and animate polynomial fits of increasing degree ---
        degrees = [0, 1, 2, 3, 5]
        colors = [PURPLE, GREEN, BLUE, ORANGE, YELLOW]
        legends = VGroup()
        fit_curves = VGroup()
        betas = []
        x_smooth = np.linspace(-1.05, 1.05, 400)

        for deg, color in zip(degrees, colors):
            beta, _ = fit_polynomial_least_squares(x, y, deg)
            betas.append(beta)
            y_fit = poly_predict(beta, x_smooth)
            points = [ax.c2p(float(xx), float(yy)) for xx, yy in zip(x_smooth, y_fit)]
            path = VMobject(color=color, stroke_width=3)
            path.set_points_as_corners(points)
            fit_curves.add(path)

            swatch = Line(ORIGIN, RIGHT * 0.6, color=color, stroke_width=6)
            label = Tex(f"deg={deg}").scale(0.6).next_to(swatch, RIGHT, buff=0.12)
            legends.add(VGroup(swatch, label))

        legend_group = legends.arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        legend_group.next_to(title, DR).shift(LEFT * 3.5)
        self.play(FadeIn(legend_group))
        self.play(FadeOut(sample_group))

        # --- Animate fits with evolving β ---
        current_coeff_display = None
        with self.voiceover(text="5"):
            for i, curve in enumerate(fit_curves):
                beta = betas[i]
                coeffs = [f"{b:.3f}" for b in beta]
                coeff_tex = MathTex(
                    r"\beta = \begin{bmatrix}" + " \\\\ ".join(coeffs) + r"\end{bmatrix}"
                ).scale(0.7)
                coeff_tex.next_to(normal, UP).shift(UP * 0.2)

                if current_coeff_display is None:
                    self.play(Create(curve), FadeIn(coeff_tex), run_time=1.2)
                    current_coeff_display = coeff_tex
                else:
                    self.play(Create(curve), ReplacementTransform(current_coeff_display, coeff_tex), run_time=1.2)
                    current_coeff_display = coeff_tex

                self.wait(0.6)

        self.wait(0.5)

        # Highlight the key idea
        statement = MathTex(
            r"\text{Polynomial regression }=\text{ linear regression on }\varphi(x)",
        **no_color_map).to_edge(DOWN, buff=0.1)
        with self.voiceover(text="6"):
            self.play(Write(statement))
        
        self.wait(1.6)
        
        # Cleanup
        self.play(FadeOut(current_coeff_display, statement, linear_form, normal, title, legend_group, *fit_curves, dots, ax))
        self.wait(0.6)




class ThumbnailLinearRegression(Scene):
    def construct(self):
        # --- Background / camera ---
        self.camera.background_color = "#071029"  # dark navy

        # --- Left: axes + data points ---
        axes = Axes(
            x_range=[0, 9, 1],
            y_range=[0, 10, 1],
            x_length=5.5,
            y_length=5.5,
            tips=False,
            axis_config={"include_numbers": False},
        ).to_edge(LEFT, buff=0.6)

        # generate toy data
        np.random.seed(1)
        x = np.linspace(1, 8, 11)
        y = x + np.random.normal(0, 1, 11)

        # dots (blue)
        dots = VGroup(*[
            Dot(axes.c2p(float(xx), float(yy)), radius=0.12, color=BLUE)
            for xx, yy in zip(x, y)
        ])

        # compute least-squares best fit
        X = np.vstack([x, np.ones(len(x))]).T
        sol, *_ = np.linalg.lstsq(X, y, rcond=None)
        m_opt, b_opt = sol[0], sol[1]

        # best-fit line (bright yellow, thick)
        best_line = Line(
            axes.c2p(0, m_opt * 0 + b_opt),
            axes.c2p(9, m_opt * 9 + b_opt),
            stroke_width=10,
            color=YELLOW
        )

        # a faint initial guess line (subtle, gray)
        init_line = Line(
            axes.c2p(0, 0.2 * 0 + 0.5),
            axes.c2p(9, 0.2 * 9 + 0.5),
            stroke_width=6,
            color=GREY_B
        ).set_opacity(0.45)

        # sample residual (white) for emphasis
        sample_x = x[len(x)//2]
        sample_y = y[len(x)//2]
        residual = Line(
            axes.c2p(sample_x, m_opt * sample_x + b_opt),
            axes.c2p(sample_x, sample_y),
            stroke_width=4,
            color=WHITE
        ).set_opacity(0.9)

        # Add left visuals to the scene (world-space)
        self.add(axes, dots, init_line, best_line, residual)

        # --- Right: big title text (fixed in frame or approximated) ---
        title = Text("LINEAR\nREGRESSION", font_size=96, weight=BOLD).set_color(WHITE)
        subtitle = Text("Intuition & Derivation", font_size=30).set_color("#d1d5db")

        # group for background sizing
        text_group = VGroup(title, subtitle).arrange(DOWN, aligned_edge=LEFT, buff=0.12)

        # make a rounded rectangle sized to the text group
        bg_rect = RoundedRectangle(
            corner_radius=0.25,
            width=text_group.width + 1.0,
            height=text_group.height + 0.9,
            fill_color="#020617",
            fill_opacity=0.6,
            stroke_width=0
        )

        # Center text_group and bg_rect in frame coordinates (we want them screen-fixed)
        # We'll position them relative to the frame's center using always_redraw or add_fixed_in_frame_mobjects.
        def place_fixed_items():
            # compute a target point in frame coordinates: near the right edge
            frame = self.camera.frame
            # get frame edges in world coordinates
            right_edge = frame.get_right()[0]
            top_edge = frame.get_top()[1]
            # place text_group at a screen-right position (convert to world coords by using frame center)
            # We approximate by using .to_edge on copies and returning them.
            tg = text_group.copy()
            tg.to_edge(RIGHT, buff=0.6)
            tg.move_to(tg.get_center())  # ensure its center is consistent
            bg = bg_rect.copy().move_to(tg.get_center())
            return bg, tg

        # If the Scene has add_fixed_in_frame_mobjects, use it (preferred).
        if hasattr(self, "add_fixed_in_frame_mobjects"):
            bg_fixed, tg_fixed = place_fixed_items()
            # add as fixed-in-frame objects so they stay crisp
            self.add_fixed_in_frame_mobjects(bg_fixed, tg_fixed)
            # but we also need the Text mobjects themselves (they are not automatically included)
            # Some versions expect Mobjects already in frame coords; to be safe:
            self.add_fixed_in_frame_mobjects(title, subtitle)
            # align title and subtitle similarly (title.to_edge will use frame coordinates)
            title.to_edge(RIGHT, buff=0.6)
            subtitle.next_to(title, DOWN, aligned_edge=LEFT, buff=0.18)
        else:
            # fallback: keep them as normal objects but update their positions each frame
            # so they behave like fixed-in-frame objects.
            # create always-updating copies and add them to scene
            def fixed_bg():
                bg, tg = place_fixed_items()
                return bg

            def fixed_text_group():
                bg, tg = place_fixed_items()
                # position title/subtitle inside tg
                title.to_edge(RIGHT, buff=0.6)
                subtitle.next_to(title, DOWN, aligned_edge=LEFT, buff=0.18)
                return VGroup(title, subtitle)

            bg_redraw = always_redraw(lambda: fixed_bg())
            text_redraw = always_redraw(lambda: fixed_text_group())
            self.add(bg_redraw, text_redraw)

        # Add badge (channel name) at bottom-right; try fixed-in-frame if available
        badge = RoundedRectangle(
            width=1.4, height=0.5, corner_radius=0.12,
            fill_color="#ffcc00", fill_opacity=1.0, stroke_width=0
        )
        badge_text = Text("YourName", font_size=18, weight=BOLD).set_color("#071029")
        badge_group = VGroup(badge, badge_text)
        badge_group.arrange(RIGHT, buff= -1.0)  # stack text on rectangle center
        badge_group.to_corner(DR, buff=0.32)

        if hasattr(self, "add_fixed_in_frame_mobjects"):
            self.add_fixed_in_frame_mobjects(badge_group)
        else:
            # fallback: use always_redraw to keep it pinned
            self.add(always_redraw(lambda: badge_group))

        # tiny camera tweak for better balance
        self.play(self.camera.frame.animate.set_width(self.camera.frame.get_width() * 1.02), run_time=0.4)
        self.wait(0.2)

        # Done — final frame will be saved by running manim with -s
        self.wait(0.5)
