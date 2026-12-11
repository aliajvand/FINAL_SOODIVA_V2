import type { Metadata } from "next";
import "./globals.css";
import { ThemeProvider } from "@/components/ui/ThemeProvider";

export const metadata: Metadata = {
  title: "سَنجه | پلتفرم هوش تصمیم‌یار شبکه پخش، تقاضا و قیمت‌گذاری",
  description:
    "هوشمندی تصمیم‌گیری مدیران پخش مویرگی شامل تحلیل رفتار شبکه، بازیابی کسری موجودی، پیش‌بینی تقویمی و بهینه‌سازی سود سبد",
  manifest: "/manifest.json",
};

const THEME_INIT_SCRIPT = `
(function(){
  try {
    var saved = localStorage.getItem("sanjeh-theme");
    var theme = (saved === "light" || saved === "dark") ? saved : "dark";
    var root = document.documentElement;
    root.dataset.theme = theme;
    root.classList.toggle("dark", theme === "dark");
  } catch (e) {}
})();
`;

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="fa" dir="rtl" data-theme="dark" className="dark" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }} />
      </head>
      <body className="min-h-dvh antialiased">
        <ThemeProvider>{children}</ThemeProvider>
      </body>
    </html>
  );
}
