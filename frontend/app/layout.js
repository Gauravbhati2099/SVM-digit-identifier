import "./globals.css";

export const metadata = {
  title: "Digit Vision",
  description: "Draw a handwritten digit and send it to a FastAPI backend for prediction.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
