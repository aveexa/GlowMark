import { initializeApp, getApps, FirebaseApp } from "firebase/app";
import { getAuth, Auth } from "firebase/auth";
import { getFirestore, Firestore } from "firebase/firestore";

// Your web app's Firebase configuration
const firebaseConfig = {
  apiKey: "AIzaSyBA69EHo4ZQQ6GQlynKGAiT9ph6jFBCfI4",
  authDomain: "glow-mark.firebaseapp.com",
  projectId: "glow-mark",
  storageBucket: "glow-mark.firebasestorage.app",
  messagingSenderId: "467570655955",
  appId: "1:467570655955:web:3b43fd900f9d7f53a54a26"
};

// Initialize Firebase
let app: FirebaseApp;
if (!getApps().length) {
  app = initializeApp(firebaseConfig);
} else {
  app = getApps()[0];
}

// Initialize Firebase services
export const auth: Auth = getAuth(app);
export const db: Firestore = getFirestore(app);

export default app;
