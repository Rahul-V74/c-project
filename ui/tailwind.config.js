/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Sora", "system-ui", "sans-serif"],
        display: ["Space Grotesk", "system-ui", "sans-serif"],
      },
      boxShadow: {
        card: "0 20px 40px -30px rgba(15, 23, 42, 0.35)",
        glow: "0 0 0 1px rgba(148, 163, 184, 0.15), 0 18px 30px -20px rgba(59, 130, 246, 0.45)",
      },
      colors: {
        ink: "#0f172a",
        mist: "#f6f7fb",
        accent: "#2563eb",
      },
    },
  },
  plugins: [],
};
