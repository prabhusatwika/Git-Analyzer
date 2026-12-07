"use server";

import { AuthError } from "next-auth";

import { signIn, signOut } from "@/auth";
import { AUTH_ROUTES } from "@/lib/auth/constants";

export interface SignInActionState {
  error: string | null;
}

/** Initiate GitHub OAuth sign-in and redirect to the dashboard on success. */
export async function signInWithGitHub(
  _previousState: SignInActionState,
  _formData: FormData,
): Promise<SignInActionState> {
  void _previousState;
  void _formData;
  try {
    await signIn("github", { redirectTo: AUTH_ROUTES.dashboard });
    return { error: null };
  } catch (error) {
    // Auth.js documents AuthError as the sign-in failure type. Rethrowing every
    // other error preserves Next.js redirect signals from successful sign-in.
    if (error instanceof AuthError) {
      return { error: "GitHub sign-in failed. Please try again." };
    }
    throw error;
  }
}

/** Sign the user out and redirect to the landing page. */
export async function signOutUser() {
  await signOut({ redirectTo: "/" });
}
