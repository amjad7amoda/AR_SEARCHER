\# T4 — Tracking \& Robustness



\## حالة العمل



تم تنفيذ الجزء الأساسي من الطلب الرابع وإجراء الاختبارات الآلية وتحسين التتبع.



الملف المعتمد لاستكمال العمل هو:

`Main\_Project\_T4\_Release.ipynb`



النتائج السابقة موجودة ضمن:

`results\_t4\_final/`



\## النتائج السابقة



| Metric | Result |

|---|---:|

| Recognition Accuracy | 99% |

| Static Full Detection | 1.67% |

| Video Full Detection | 7.48% |

| Minimum Reliable Cell Size | 15.36 px |

| Maximum Readable Tilt | 55° |

| Maximum Reliable Tracking Tilt | 66° |

| Maximum Rotation Error | 2.99 px |

| Rotation Tracking Continuity | 100% |

| Tested Occlusion | 25% |

| Processing Speed | 3.38 FPS |



\## حالة الاختبارات قبل تعديلات Release الأخيرة



\- Static Scene: PASS

\- Rotation: PASS

\- Tilt Tracking: FAIL

\- Scale Tracking: PASS

\- Occlusion: PASS

\- Lighting: PASS

\- Motion Blur: PASS

\- Temporal Voting: PASS

\- Negative Images: FAIL

\- Lost and Recovery: PASS

\- Paper Replacement: NOT VERIFIED



\## المطلوب استكماله



\- \[ ] إعادة تشغيل جميع الاختبارات على نسخة Release.

\- \[ ] التحقق من معالجة الإمالة الشديدة.

\- \[ ] التحقق من الصور السلبية، خصوصاً Screenshot (299).png التي تحتوي على رقعة فعلية.

\- \[ ] التحقق من تبديل الورقة وصحة Ground Truth للورقة الثانية.

\- \[ ] اختبار الكاميرا عملياً باستخدام ورقة مطبوعة أو صورة على الموبايل.

\- \[ ] معالجة المشاكل المتبقية وتوثيق النتائج النهائية.



\## تشغيل الكاميرا



بعد تشغيل خلايا التعريفات اللازمة:



```python

tracker, logs = run\_t4(0)

```



\## ملاحظات



\- الداتا اللازمة موجودة ضمن المستودع.

\- لا داعي لإعادة تنفيذ الطلب الرابع من الصفر.

\- يجب المحافظة على الطلبات السابقة.

\- معايير 95% لدقة القراءة و5 px للخطأ الهندسي هي معايير تقييم تجريبية.

\- قياسات الإمالة والحجب وحجم الخلية تحتاج إلى تحقق عملي بالكاميرا.

\- نسخة Release الأخيرة لم تخضع بعد لإعادة تشغيل جميع الاختبارات، لذلك النتائج المرفقة تمثل النسخة السابقة المختبرة.

