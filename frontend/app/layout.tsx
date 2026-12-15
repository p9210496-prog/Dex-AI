import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "DEX AI — General-Purpose AI",
  description:
    "DEX AI is an independently trained Indonesian-English general-purpose AI project.",
  applicationName: "DEX AI",
  colorScheme: "dark",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="id">
      <body>{children}</body>
    </html>
  );
}
