import type { Config } from "tailwindcss";

export default {
  darkMode: ["class"],
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        border: "hsl(214 32% 91%)",
        input: "hsl(214 32% 91%)",
        ring: "hsl(203 88% 53%)",
        background: "hsl(45 33% 98%)",
        foreground: "hsl(224 30% 12%)",
        primary: {
          DEFAULT: "hsl(203 88% 53%)",
          foreground: "hsl(210 40% 98%)",
        },
        secondary: {
          DEFAULT: "hsl(32 83% 92%)",
          foreground: "hsl(24 25% 20%)",
        },
        muted: {
          DEFAULT: "hsl(48 24% 94%)",
          foreground: "hsl(220 12% 36%)",
        },
        accent: {
          DEFAULT: "hsl(152 48% 92%)",
          foreground: "hsl(160 36% 22%)",
        },
        card: {
          DEFAULT: "hsl(0 0% 100%)",
          foreground: "hsl(224 30% 12%)",
        },
      },
      borderRadius: {
        lg: "1rem",
        md: "0.75rem",
        sm: "0.5rem",
      },
      fontFamily: {
        sans: ["'Plus Jakarta Sans'", "ui-sans-serif", "system-ui"],
      },
      boxShadow: {
        panel: "0 18px 40px rgba(15, 23, 42, 0.08)",
      },
    },
  },
  plugins: [],
} satisfies Config;
