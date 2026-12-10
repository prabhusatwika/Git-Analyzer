
import { Footer } from "@/components/layout/footer";
import { Header } from "@/components/layout/header";
import { FAQ } from "@/components/marketing/faq";
import { Features } from "@/components/marketing/features";
import { Hero } from "@/components/marketing/hero";
import { HowItWorks } from "@/components/marketing/how-it-works";

export default function Home() {
  return (
    <>
      <Header />

      <main>
        <Hero />
        <Features />
        <HowItWorks />
        <FAQ />
      </main>

      <Footer />
    </>
  );
}
